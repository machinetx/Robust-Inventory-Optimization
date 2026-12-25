"""Independent known answers and deterministic mathematical properties."""

from math import isclose, sqrt
import random
from statistics import mean, stdev, quantiles
from src.decision_context import DecisionContext
from src.simulation.state import Product, Order, Resource
from src.policies import PolicyConfig, propose
from src.policies.statistics import inverse_cdf, protection_samples
from src.policies.rounding import legalize
from .study import table, SPEC, NAMES

EPS = 1e-9


def synthetic(
    y=(100,) * 24,
    ip=0,
    *,
    lead=1,
    k=50,
    h=1,
    moq=0,
    pack=1,
    divisible=False,
    pipe=(),
    debt=None,
):
    y = tuple(y)
    product = Product(
        "A",
        7,
        10,
        holding_cost=h,
        fixed_order_cost=k,
        lead_time=lead,
        minimum_order_quantity=moq,
        order_multiple=pack,
        is_divisible=divisible,
    )
    net = ip - sum(o.remaining_quantity for o in pipe)
    backlog = max(0, -net) if debt is None else debt
    deciles = quantiles(y, n=10, method="inclusive")
    return DecisionContext(
        25,
        25,
        1,
        24,
        "synthetic",
        ("A",),
        (y,),
        ((10,) * 24,),
        (mean(y),),
        (stdev(y),),
        ((deciles[0], deciles[4], deciles[8]),),
        (product,),
        Resource(25, 1e8, 1e8),
        ("scaled_sales_unit" if divisible else "item", "synthetic", "slot", "week"),
        (),
        (net + backlog,),
        (backlog,),
        tuple(pipe),
        (ip,),
    )


def one(c, name, **settings):
    return propose(c, PolicyConfig(name, **settings))[0]


def hand():
    records = []

    def expect(case, condition, field, expected, actual):
        delta = actual - expected
        records.append(
            dict(
                case=case,
                condition=condition,
                field=field,
                expected=expected,
                actual=actual,
                difference=delta,
                status="PASS" if abs(delta) <= EPS else "FAIL",
            )
        )

    # Sum of squared deviations 9200, denominator 23. z=.95 from independent normal table.
    y = [100 + sign * v for v in [20] * 8 + [30, 20, 10, 0] for sign in (-1, 1)]
    a = one(synthetic(y, 150), "B0")
    for key, value in dict(
        estimated_mean=100,
        estimated_std=20,
        mean_protection=200,
        std_protection=28.2842712474619,
        safety_stock=46.52348614706695,
        target_inventory=246.52348614706695,
        raw_order_quantity=96.52348614706695,
        proposed_quantity=97,
    ).items():
        expect(1, "IP=150, R=L=1", key, value, getattr(a, key))
    b = one(synthetic(), "B1")
    expect(
        2,
        "K=50, mu=100, h=1",
        "economic_order_quantity",
        100,
        b.economic_order_quantity,
    )
    expect(2, "K=50, mu=100, h=1", "proposed_quantity", 100, b.proposed_quantity)
    for ip, a, b, n in [
        (600, 0, 0, 0),
        (500, 500, 500, 1),
        (450, 500, 550, 1),
        (300, 500, 700, 1),
        (100, 500, 900, 1),
        (0, 500, 1000, 2),
        (-100, 500, 1100, 2),
    ]:
        c = synthetic([250] * 24, ip, k=500)
        for name, qty in (("B1", a), ("B2", b)):
            x = one(c, name)
            expect(3, f"IP={ip}", name + "_raw", qty, x.raw_order_quantity)
            expect(3, f"IP={ip}", name + "_triggered", int(ip <= 500), int(x.triggered))
        expect(
            3,
            f"IP={ip}",
            "B1_legal_multi",
            n * 500,
            one(c, "B1", multi_batch=True).proposed_quantity,
        )
    rank, q = inverse_cdf((80, 85, 90, 95, 100, 110, 120, 140, 160, 200), 0.9)
    expect(4, "alpha=0.90", "rank", 9, rank)
    expect(4, "alpha=0.90", "nearest_rank", 160, q)
    for num, raw, moq, pack, answer in (
        (5, 13, 10, 6, 18),
        (6, 5, 20, 5, 20),
        (7, 0, 20, 5, 0),
    ):
        expect(
            num,
            f"raw={raw}, MOQ={moq}, multiple={pack}",
            "legal_quantity",
            answer,
            legalize(raw, moq, pack).packed,
        )
    for name in ("B0", "B3"):
        expect(
            8,
            "24 x 100, P=2",
            name + "_target",
            200,
            one(synthetic(), name).target_inventory,
        )
    c = synthetic(
        ip=25,
        pipe=(Order("o1", "A", 23, 26, 30, 20), Order("o2", "A", 24, 27, 15, 15)),
        debt=10,
    )
    a = one(c, "B0")
    expect(9, "OH=0, IT=20+15, BO=10", "position", 25, a.inventory_position)
    expect(9, "OH=0, IT=20+15, BO=10", "raw_order", 175, a.raw_order_quantity)
    c = synthetic([0] * 11 + [120] + [0] * 12, 30)
    b0, b3 = one(c, "B0"), one(c, "B3")
    for k, expected, actual in [
        ("mean", 5, b0.estimated_mean),
        ("sd", sqrt(600), b0.estimated_std),
        ("normal", 66.9794010578779, b0.target_inventory),
        ("sample_size", 23, b3.sample_size),
        ("distinct", 2, b3.unique_sample_count),
        ("rank", 22, b3.quantile_rank),
        ("empirical", 120, b3.target_inventory),
        ("tail", 0, b3.tail_observation_count),
        ("B3_raw", 90, b3.raw_order_quantity),
    ]:
        expect(10, "one interior spike of 120", k, expected, actual)
    return records


def properties():
    rng = random.Random(SPEC["properties_seed"])
    results = {}

    def verify(policy, label, ok, error=0):
        r = results.setdefault(
            (policy, label),
            dict(
                policy=policy,
                property=label,
                checks=0,
                failed=0,
                max_absolute_error=0.0,
                first_failed_trial=None,
            ),
        )
        r["checks"] += 1
        r["max_absolute_error"] = max(r["max_absolute_error"], abs(error))
        if not ok:
            r["failed"] += 1
            if r["first_failed_trial"] is None:
                r["first_failed_trial"] = trial

    def near(policy, label, a, b):
        verify(policy, label, isclose(a, b, rel_tol=0, abs_tol=EPS), a - b)

    for trial in range(SPEC["properties_trials"]):
        d = rng.randint(1, 250)
        k, h = rng.randint(1, 150), rng.randint(1, 20)
        lead = rng.randint(1, 5)
        y = tuple(rng.randrange(0, 400) for _ in range(24))
        base = synthetic(y, lead=lead, k=k, h=h)
        alpha = SPEC["alpha_grid"]
        a = one(base, "B0")
        normal = [one(base, "B0", alpha=x).target_inventory for x in alpha]
        verify("B0", "分位数单调", normal == sorted(normal))
        higher = one(synthetic(y, 1000, lead=lead, k=k, h=h), "B0")
        verify("B0", "库存位置单调", higher.raw_order_quantity <= a.raw_order_quantity)
        near("B0", "常数需求零安全库存", one(synthetic([d] * 24), "B0").safety_stock, 0)
        for x in (a, higher):
            near(
                "B0",
                "补货后达到或超过目标",
                x.inventory_position + x.raw_order_quantity,
                max(x.inventory_position, x.target_inventory),
            )
        longer = one(synthetic(y, lead=lead + 1), "B0")
        verify("B0", "交期增加目标不降", longer.target_inventory >= a.target_inventory)
        sums = tuple(sum(y[j : j + lead + 1]) for j in range(24 - lead))
        agg = one(base, "B0", normal_on_totals=True)
        near(
            "B0",
            "同样本正态对照",
            agg.target_inventory,
            mean(sums) + 1.6448536269514722 * stdev(sums),
        )

        def batch(fixed, mu, hold):
            return one(
                synthetic([mu] * 24, k=fixed, h=hold), "B1"
            ).economic_order_quantity

        q = batch(k, d, h)
        near("B1", "四倍固定费", batch(4 * k, d, h), 2 * q)
        near("B1", "四倍均量", batch(k, 4 * d, h), 2 * q)
        near("B1", "四倍持有费", batch(k, d, 4 * h), q / 2)
        near("B1", "EOQ 两项成本相等", k * d / q, h * q / 2)
        s = d * (lead + 1)
        xs = [
            synthetic([d] * 24, ip, lead=lead, k=k, h=h)
            for ip in (s + 1, s, s - 1, -d, -1000000)
        ]
        sq = [one(c, "B1") for c in xs]
        ss = [one(c, "B2") for c in xs]
        verify(
            "B1",
            "触发后合法批量固定",
            len({x.proposed_quantity for x in sq[1:]}) == 1
            and sq[1].proposed_quantity > 0,
        )
        verify(
            "B1", "未触发零采购", not sq[0].triggered and sq[0].proposed_quantity == 0
        )
        for c in xs[1:]:
            multi = one(c, "B1", multi_batch=True)
            after = multi.inventory_position + multi.proposed_quantity
            verify(
                "B1",
                "多批次最小严格跨越",
                after > s and after - multi.fixed_legal_batch <= s,
            )
        verify(
            "B2", "高于阈值不触发", not ss[0].triggered and ss[0].proposed_quantity == 0
        )
        verify("B2", "等于阈值触发", ss[1].triggered and ss[1].reorder_point == s)
        raw = [r.raw_order_quantity for r in ss[1:]]
        verify("B2", "位置降低订单不减", raw == sorted(raw))
        for x, z in zip(sq[1:], ss[1:]):
            near(
                "B2",
                "同阈值 B2 与 B1 理论差",
                z.raw_order_quantity - x.raw_order_quantity,
                s - x.inventory_position,
            )
            verify("B2", "目标不低于阈值", z.target_inventory >= z.reorder_point)
        c = synthetic([d] * 24, -d, k=k, h=h, lead=lead, divisible=True)
        b = one(c, "B2")
        near(
            "B2",
            "无粒度无 MOQ 回到目标",
            b.inventory_position + b.proposed_quantity,
            b.target_inventory,
        )
        grid = [one(base, "B3", alpha=x) for x in alpha]
        targets = [x.target_inventory for x in grid]
        verify("B3", "经验目标样本范围", all(v in sums for v in targets))
        verify("B3", "目标分位数单调", targets == sorted(targets))
        shuffled = list(sums)
        rng.shuffle(shuffled)
        verify(
            "B3",
            "累计样本排列不变",
            all(inverse_cdf(shuffled, x)[1] == v for x, v in zip(alpha, targets)),
        )
        verify("B3", "原序列按连续窗口求和", protection_samples(y, lead + 1) == sums)
        ordered = [0] * 22 + [1, 2]
        split = [1] + [0] * 22 + [2]
        verify(
            "B3",
            "原序列重排反例",
            sorted(protection_samples(ordered, 2))
            != sorted(protection_samples(split, 2)),
        )
        near(
            "B3",
            "常量时与 B0 相等",
            one(xs[0], "B3").target_inventory,
            one(xs[0], "B0").target_inventory,
        )
        verify(
            "B3",
            "高分位秩碰撞",
            grid[-1].quantile_rank == grid[-2].quantile_rank
            and targets[-1] == targets[-2] == max(sums),
        )
        moq = rng.randint(0, 1000)
        pack = rng.choice((1, 6, 12, 24))
        c = synthetic(
            y, rng.randint(-700, 1500), lead=lead, k=k, h=h, moq=moq, pack=pack
        )
        for name in NAMES:
            x = one(c, name)
            qty = x.proposed_quantity
            verify(
                name,
                "非负整件与 MOQ 包装",
                type(qty) is int
                and qty >= 0
                and (not qty or qty >= moq and qty % pack == 0),
            )
            verify(
                name,
                "合法化后最小整包",
                qty == 0
                if x.raw_order_quantity == 0
                else qty - pack < max(moq, x.raw_order_quantity) <= qty,
            )
            verify(name, "重复性", x == one(c, name))
    return [
        r | dict(status="FAIL" if r["failed"] else "PASS") for r in results.values()
    ]


if __name__ == "__main__":
    for name, fn in [
        ("hand_calculation_cases", hand),
        ("policy_property_tests", properties),
    ]:
        rows = fn()
        table(name, rows)
        print(name, len(rows), sum(r.get("checks", 1) for r in rows))
        errors = [r for r in rows if r["status"] != "PASS"]
        if errors:
            raise AssertionError(errors)
