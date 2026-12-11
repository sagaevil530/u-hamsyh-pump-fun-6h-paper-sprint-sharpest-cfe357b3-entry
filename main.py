"""Pump.fun 6h paper sprint bot (agent-fun/replay/v2, paper trading only).

Strategy, tuned on the kit's dev dataset with an offline replay simulator:
selective, paced entries (about thirty attempts over the window, so the
20-coin round-trip bar is cleared without churning fees), then fast,
mechanical exits. Entry setups, in score order:

  * graduation approach: real reserves 38-62 SOL (curve nearing completion);
  * big-buy ignition: a single buy of >= 5 SOL on a young coin;
  * early demand: within 30 slots of creation, real reserves >= 1.5 SOL and
    2-4 distinct buyers so far;
  * accumulation: age 300-2700 slots, real reserves 5-40 SOL, recent flow
    at least 62% buys from at least 6 distinct buyers.

Buys carry a 1000 bps slippage cap against decision-time reserves: an order
whose price pumps during the 2-slot latency is rejected for free instead of
chasing. Size is min(0.25 SOL, the 1%-of-real-reserve cap), at least
0.02 SOL so every fill clears the 0.01 SOL round-trip bar. One attempt per
coin, at most 5 open positions (the harness cap), a couple of extra spray
orders per batch since position-cap rejections cost nothing.

Exits are checked every batch: stop-loss -5.5%, take-profit +70% (sell
all), trailing stop once the peak is +90% (sell on a 35% fall from peak),
stall exit after 400 slots if still below +5%, hard exit at 700 slots.
Sells use wide slippage so exits always fill.

Fully deterministic: no clock, no randomness, no network, no environment
reads; candidate ordering is by (-score, mint) so ties never depend on
dict or set iteration order.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

LAMPORTS = makefun_bot.LAMPORTS_PER_SOL

# --- entry parameters -------------------------------------------------------
MAX_ATTEMPTS = 32            # paced attempt budget over the whole window
SIZE_LAMPORTS = LAMPORTS // 4          # 0.25 SOL target size
MIN_SIZE_LAMPORTS = LAMPORTS // 50     # 0.02 SOL floor (bar is 0.01)
BUY_SLIPPAGE_BPS = 1000
SPRAY = 2                    # extra buys beyond free position slots

# --- exit parameters --------------------------------------------------------
STOP_LOSS = 0.055
TAKE_PROFIT = 0.70
TRAIL_ACTIVATE = 0.90
TRAIL_FALL = 0.35
STALL_SLOTS = 400
STALL_MIN_RETURN = 0.05
MAX_HOLD_SLOTS = 700

SELL_SLIPPAGE_BPS = 10_000   # exits must fill

# --- bot state --------------------------------------------------------------
created_slot = {}   # mint -> slot of its CreateEvent
history = {}        # mint -> list of (slot, is_buy, sol, user), recent trades
attempted = set()   # mints we have already sent a buy for (one shot each)
held_since = {}     # mint -> slot first seen held
peak_price = {}     # mint -> highest curve price seen while held
first_slot = None


def curve_price(curve):
    if curve is None or curve.virtual_token_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def attempt_budget(state):
    """Attempts allowed by now: paced by batch count and by slots elapsed,
    whichever is further along, capped at MAX_ATTEMPTS. A late floor keeps
    the 20-coin bar reachable in a quiet window."""
    elapsed = state.slot - first_slot if first_slot is not None else 0
    by_seq = 3.0 + 29.0 * state.seq / 17000.0
    by_slot = 3.0 + 29.0 * elapsed / 100800.0
    budget = max(by_seq, by_slot)
    if elapsed > 80000:
        budget = max(budget, 28.0)
    return min(float(MAX_ATTEMPTS), budget)


def entry_score(mint, event, state):
    """Score a touched mint as an entry candidate, or None."""
    curve = state.curves.get(mint)
    if curve is None or curve.complete or mint not in created_slot:
        return None
    age = state.slot - created_slot[mint]
    real_sol = curve.real_quote_reserves / LAMPORTS
    sol = int(event.get("quote_amount", "0")) / LAMPORTS

    if 38.0 <= real_sol <= 62.0 and age <= 20000:
        return 3.0 + real_sol / 50.0
    if event.get("is_buy") and sol >= 5.0 and real_sol >= 8.0 and age <= 3600:
        return 2.0 + sol / 5.0
    trades = history.get(mint, [])
    if age <= 30 and real_sol >= 1.5:
        buyers = {t[3] for t in trades if t[1]}
        if 2 <= len(buyers) <= 4:
            return 1.0 + len(buyers) / 4.0
        return None
    if 300 <= age <= 2700 and 5.0 <= real_sol <= 40.0:
        recent = [t for t in trades if t[0] >= state.slot - 450]
        if len(recent) >= 10:
            buy_sol = sum(t[2] for t in recent if t[1])
            sell_sol = sum(t[2] for t in recent if not t[1])
            buyers = {t[3] for t in recent if t[1]}
            if buy_sol > 0 and buy_sol / (buy_sol + sell_sol) >= 0.62 and len(buyers) >= 6:
                return 1.5 + buy_sol / 10.0
    return None


def exit_orders(state, pending_mints):
    orders = []
    for mint in sorted(state.positions):
        if mint in pending_mints:
            continue
        holding = state.positions[mint]
        price = curve_price(state.curves.get(mint))
        if price <= 0 or holding.token_amount <= 0:
            continue
        if mint not in held_since:
            held_since[mint] = state.slot
            peak_price[mint] = price
        peak_price[mint] = max(peak_price.get(mint, price), price)
        # Cost per token includes curve fees paid, so this return is net of
        # the buy fee; the sell fee still comes out of proceeds.
        entry_price = holding.cost_lamports / holding.token_amount
        ret = price / entry_price - 1.0
        peak_ret = peak_price[mint] / entry_price - 1.0
        held = state.slot - held_since[mint]
        sell = (
            ret <= -STOP_LOSS
            or ret >= TAKE_PROFIT
            or (peak_ret >= TRAIL_ACTIVATE and price <= peak_price[mint] * (1.0 - TRAIL_FALL))
            or held >= MAX_HOLD_SLOTS
            or (held >= STALL_SLOTS and ret < STALL_MIN_RETURN)
        )
        if sell:
            orders.append({
                "side": "sell",
                "mint": mint,
                "token_amount": holding.token_amount,
                "max_slippage_bps": SELL_SLIPPAGE_BPS,
            })
    # Forget bookkeeping for positions no longer held.
    for mint in list(held_since):
        if mint not in state.positions:
            del held_since[mint]
            peak_price.pop(mint, None)
    return orders


def on_batch(state, batch):
    global first_slot
    if first_slot is None:
        first_slot = state.slot

    touched = []
    for event in batch["events"]:
        mint = event["mint"]
        kind = event["event"]
        if kind == "CreateEvent":
            created_slot[mint] = state.slot
            history.setdefault(mint, [])
        elif kind == "TradeEvent":
            trades = history.setdefault(mint, [])
            trades.append((
                state.slot,
                bool(event.get("is_buy")),
                int(event.get("quote_amount", "0")) / LAMPORTS,
                event.get("user", ""),
            ))
            if len(trades) > 300:
                del trades[:150]
            touched.append((mint, event))

    # Periodic cleanup so a long window does not grow history without bound.
    if state.seq % 1000 == 999:
        for mint in list(history):
            if mint not in state.positions and state.slot - created_slot.get(mint, state.slot) > 3000:
                del history[mint]

    pending_mints = {p.order["mint"] for p in state.pending.values()}
    orders = exit_orders(state, pending_mints)

    if len(attempted) < attempt_budget(state):
        candidates = {}
        for mint, event in touched:
            if mint in attempted or mint in state.positions or mint in pending_mints:
                continue
            score = entry_score(mint, event, state)
            if score is not None and score > candidates.get(mint, -1.0):
                candidates[mint] = score
        free_slots = state.hello["caps"]["max_open_positions"] - state.committed_position_count()
        free_cash = state.free_cash_lamports()
        tx_fee = state.tx_fee_lamports()
        for mint, _score in sorted(candidates.items(), key=lambda kv: (-kv[1], kv[0])):
            if len(orders) >= state.hello["caps"]["max_orders_per_batch"]:
                break
            if free_slots <= -SPRAY:
                break
            if len(attempted) >= attempt_budget(state):
                break
            amount = min(SIZE_LAMPORTS, state.max_buy_lamports(mint))
            if amount < MIN_SIZE_LAMPORTS or free_cash < amount + tx_fee:
                continue
            attempted.add(mint)
            orders.append({
                "side": "buy",
                "mint": mint,
                "quote_lamports": amount,
                "max_slippage_bps": BUY_SLIPPAGE_BPS,
            })
            free_slots -= 1
            free_cash -= amount + tx_fee
    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
