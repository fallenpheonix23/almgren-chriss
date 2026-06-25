# Almgren-Chriss: How to Sell a Big Stock Position Without Wrecking the Price

## The problem, in one breath

Say you own **1 million shares** and you need to sell all of them.

- **Dump it all at once** → your own selling crashes the price and you get a terrible deal.
- **Sell painfully slowly** → the market might drift against you while you wait.

There's a sweet spot in between. This project is a **calculator that finds that sweet spot** and hands you a minute-by-minute selling schedule.

It's based on a famous 2001 finance recipe by **Almgren and Chriss**.

## What it actually does

You tell it three things:
1. How many shares to sell
2. Over how long (e.g. 5 days)
3. How nervous you are about the price moving while you wait

…and it gives you back the **best selling plan** — plus charts comparing it to the two methods most traders use.

## The three strategies it compares

| Strategy | Plain-English description |
|---|---|
| **TWAP** | Sell the same chunk every interval. Dead simple. |
| **VWAP** | Sell more when the market is busy, less when it's quiet. |
| **Almgren-Chriss (the smart one)** | Front-load your selling when you're nervous, spread it out when you're calm. |

## The one picture worth understanding

The **"efficient frontier"** chart is the whole story:

- Going **right** = trade slower = cheaper, but riskier (price might run away from you).
- Going **left** = trade faster = safer, but you pay more in impact.

Every point on the curve is a valid choice. **You pick where you want to sit.** TWAP and VWAP are just single dots at the cheap-but-risky end — the smart method gives you the whole menu.

## What you get when you run it

Six charts land in the `figures/` folder:

- The selling schedules, side by side
- How the schedule changes as you get more/less nervous
- The efficient frontier (the menu above)
- Histograms of how much each strategy actually costs across 20,000 simulated markets
- A two-stock version (selling Tesla and NVIDIA at once, where selling one nudges the other)

## How to run it

```bash
# one-time setup
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt

# check the math is correct (no internet needed)
PYTHONPATH=. ./.venv/bin/python tests/test_core.py

# run the full thing on live market data
PYTHONPATH=. ./.venv/bin/python run_demo.py --ticker TSLA --ticker2 NVDA --shares 1e6 --days 5
```

Swap `TSLA` for any ticker you like (`SPY`, `AAPL`, etc.).

## Is it accurate? (the honest part)

- **The math is rock-solid.** There are 9 automated checks, and the simulator matches the theory to **0.00% error**. That part is genuinely trustworthy.
- **One number is an educated guess.** Measuring exactly how much *your* trading moves a price needs expensive professional data (which trades were buys vs sells). Free Yahoo Finance data can't tell, so for that single input the tool uses a clearly-labeled estimate — and it *tells you* when it's estimating instead of pretending. A real trading desk would plug in better data here.

## Good to know

For an easy-to-trade stock like SPY, the smart method barely beats the simple ones — because trading SPY is cheap no matter what. The smart method earns its keep on **harder, jumpier stocks like Tesla**, where the costs and risks are much bigger. Its main job isn't a lower price tag — it's **cutting your risk** for roughly the same cost, and giving you a menu of choices the simple methods can't.

---

*Reference: R. Almgren & N. Chriss, "Optimal execution of portfolio transactions", Journal of Risk 3 (2001).*
