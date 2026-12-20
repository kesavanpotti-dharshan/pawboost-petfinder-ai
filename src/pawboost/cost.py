"""Operating cost per 1,000 users versus funds raised, for the Kaggle writeup.

Every price is a published list price with its source and the date it was checked. Every
behaviour number (how many visitors are rescuers, how many supporters give, how much) is an
assumption, not a measurement, so the module also reports a sensitivity grid.

Run ``python -m pawboost.cost`` to print the tables in Markdown.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

MB = 1_000_000
GB = 1_000_000_000


@dataclass(frozen=True)
class Prices:
    """List prices, checked 2026-12-20."""

    # USD to MYR, Bank of England rate for 2026-12-07 (poundsterlinglive.com).
    myr_per_usd: float = 4.163
    # GitHub Pages: 100 GB a month bandwidth (soft limit), free.
    # docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits
    github_pages_free_bytes_month: float = 100 * GB
    # Cloudflare Pages: "requests to static assets are free and unlimited" on every plan.
    # developers.cloudflare.com/pages/functions/pricing
    cloudflare_static_usd_per_gb: float = 0.0
    # Cloudflare Workers: free 100,000 requests a day; paid $5/month includes 10M requests,
    # then $0.30 per million. developers.cloudflare.com/workers/platform/pricing
    workers_free_requests_day: int = 100_000
    workers_paid_usd_month: float = 5.0
    workers_paid_included_requests: int = 10_000_000
    workers_usd_per_million: float = 0.30
    # Google Cloud Run (for comparison: the same model served from a server instead).
    # $0.000024 per vCPU-second, $0.0000025 per GiB-second, $0.40 per million requests.
    # cloud.google.com/run/pricing
    run_usd_per_vcpu_s: float = 0.000024
    run_usd_per_gib_s: float = 0.0000025
    run_usd_per_million_requests: float = 0.40
    # Stripe Malaysia, domestic cards and FPX: 3% + RM 1.00 per successful payment.
    # stripe.com/en-my/payments/pricing
    stripe_pct: float = 0.03
    stripe_fixed_myr: float = 1.00


@dataclass(frozen=True)
class Assumptions:
    """Behaviour and size assumptions. Sizes are measured; behaviour is assumed."""

    users: int = 1_000
    # Share of visitors who are rescuers using the photo checker; the rest are supporters.
    rescuer_share: float = 0.20
    # Photo checks per rescuer visit (each scores 5 versions in one batch).
    checks_per_rescuer: int = 3
    # Measured: models/pawpularity.onnx is 16.0 MB; the 5 site files and 5 SVGs are about
    # 58 KB raw. The 14.8 MB onnxruntime WASM file comes from the jsDelivr CDN, not our host.
    model_bytes: float = 16.0 * MB
    page_bytes: float = 0.06 * MB
    # API calls per visitor if the gallery moves to a shared backend (load gallery, pledge...).
    api_requests_per_user: int = 10
    # Server comparison: measured 14.5 ms per image on one CPU (models/pawpularity_meta.json).
    server_s_per_image: float = 0.0145
    server_gib: float = 1.0
    # Fundraising: share of supporters who complete a sponsorship, and the average gift (RM).
    donate_rate: float = 0.02
    avg_gift_myr: float = 25.0


def bytes_served(a: Assumptions) -> float:
    """Bytes our host serves per ``a.users`` first-time visitors."""
    rescuers = a.users * a.rescuer_share
    return rescuers * a.model_bytes + a.users * a.page_bytes


def per_users(a: Assumptions = Assumptions(), p: Prices = Prices()) -> dict:
    """Costs (USD) and funds (MYR) for ``a.users`` visitors."""
    rescuers = a.users * a.rescuer_share
    supporters = a.users - rescuers
    served = bytes_served(a)
    images = rescuers * a.checks_per_rescuer * 5

    # In-browser inference: the visitor's device does the work, so the server bill is 0.
    browser_inference_usd = 0.0
    # The same work on Cloud Run, billed at list price before the free tier.
    server_s = images * a.server_s_per_image
    server_inference_usd = (
        server_s * (p.run_usd_per_vcpu_s + a.server_gib * p.run_usd_per_gib_s)
        + rescuers * a.checks_per_rescuer * p.run_usd_per_million_requests / 1e6
    )
    # Shared backend for the gallery at the paid Workers marginal rate (first 10M are included).
    api_marginal_usd = a.users * a.api_requests_per_user * p.workers_usd_per_million / 1e6

    donations = supporters * a.donate_rate
    gross_myr = donations * a.avg_gift_myr
    fees_myr = donations * (a.avg_gift_myr * p.stripe_pct + p.stripe_fixed_myr)
    return {
        "users": a.users,
        "rescuers": rescuers,
        "supporters": supporters,
        "gb_served": served / GB,
        "hosting_usd": 0.0,  # within GitHub Pages' free 100 GB, or Cloudflare Pages (unlimited)
        "browser_inference_usd": browser_inference_usd,
        "server_inference_usd": server_inference_usd,
        "api_marginal_usd": api_marginal_usd,
        "donations": donations,
        "gross_myr": gross_myr,
        "fees_myr": fees_myr,
        "fee_share": fees_myr / gross_myr if gross_myr else 0.0,
        "net_myr": gross_myr - fees_myr,
        "platform_cost_myr": (api_marginal_usd + browser_inference_usd) * p.myr_per_usd,
    }


def free_tier_capacity(a: Assumptions = Assumptions(), p: Prices = Prices()) -> dict:
    """Monthly visitors each free tier can carry at assumption ``a``'s traffic mix."""
    per_user_bytes = bytes_served(a) / a.users
    return {
        "github_pages_users_month": p.github_pages_free_bytes_month / per_user_bytes,
        "workers_free_users_day": p.workers_free_requests_day / a.api_requests_per_user,
        "workers_paid_included_users_month": p.workers_paid_included_requests / a.api_requests_per_user,
    }


def sensitivity(a: Assumptions = Assumptions(), p: Prices = Prices(),
                rates=(0.005, 0.01, 0.02, 0.05), gifts=(10.0, 25.0, 50.0)) -> list[dict]:
    """Net funds per ``a.users`` visitors over a grid of donation rates and gift sizes."""
    rows = []
    for r in rates:
        for g in gifts:
            res = per_users(replace(a, donate_rate=r, avg_gift_myr=g), p)
            rows.append({"donate_rate": r, "avg_gift_myr": g, "gross_myr": res["gross_myr"],
                         "fees_myr": res["fees_myr"], "net_myr": res["net_myr"],
                         "fee_share": res["fee_share"]})
    return rows


def markdown(a: Assumptions = Assumptions(), p: Prices = Prices()) -> str:
    r = per_users(a, p)
    cap = free_tier_capacity(a, p)
    lines = [
        f"### Per {a.users:,} visitors ({a.rescuer_share:.0%} rescuers, {a.donate_rate:.0%} of supporters give RM {a.avg_gift_myr:.0f})",
        "",
        "| Item | Amount |",
        "|---|---|",
        f"| Data served by our host | {r['gb_served']:.2f} GB |",
        f"| Hosting (GitHub Pages free tier, or Cloudflare Pages) | ${r['hosting_usd']:.2f} |",
        f"| Model inference (runs in the visitor's browser) | ${r['browser_inference_usd']:.2f} |",
        f"| For comparison: the same inference on Cloud Run, list price | ${r['server_inference_usd']:.4f} |",
        f"| Shared gallery API, paid Workers marginal rate | ${r['api_marginal_usd']:.4f} |",
        f"| Sponsorships | {r['donations']:.0f} |",
        f"| Funds raised (gross) | RM {r['gross_myr']:.2f} |",
        f"| Card fees (Stripe MY, 3% + RM 1) | RM {r['fees_myr']:.2f} ({r['fee_share']:.1%}) |",
        f"| Funds to rescuers (net) | RM {r['net_myr']:.2f} |",
        "",
        "### Free-tier headroom at this traffic mix",
        "",
        f"- GitHub Pages (100 GB a month): about {cap['github_pages_users_month']:,.0f} first-time visitors a month",
        f"- Cloudflare Workers free (100,000 requests a day): about {cap['workers_free_users_day']:,.0f} visitors a day",
        f"- Cloudflare Workers paid ($5 a month, 10M requests): about {cap['workers_paid_included_users_month']:,.0f} visitors a month",
        "",
        f"### Net funds per {a.users:,} visitors (RM), by donation rate and average gift",
        "",
    ]
    rows = sensitivity(a, p)
    gifts = sorted({row["avg_gift_myr"] for row in rows})
    lines.append("| Donate rate | " + " | ".join(f"RM {g:.0f} gift" for g in gifts) + " |")
    lines.append("|---|" + "---|" * len(gifts))
    for rate in sorted({row["donate_rate"] for row in rows}):
        cells = [f"{row['net_myr']:.0f} ({row['fee_share']:.0%} fees)"
                 for row in rows if row["donate_rate"] == rate]
        lines.append(f"| {rate:.1%} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(markdown())
