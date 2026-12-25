"""Independent expected values, no computed reference solutions."""

from .experiments import save, step
from src.simulation.engine import Engine
from src.simulation.state import Product, Order, Resource, State, Scenario, LOST, BACK
from src.simulation.accounting import Terminal


def fixture(
    stock=0,
    *,
    mode=LOST,
    pipe=(),
    capacity=1000,
    budget=10000,
    debt=0,
    ps=None,
    terminal=Terminal(),
    **kwargs,
):
    products = ps or (Product("A", 7, 10, **kwargs),)
    oh = (stock,) if ps is None else stock
    s = State(5, oh, (debt,) * len(products), tuple(pipe))
    unit = "scaled_sales_unit" if products[0].is_divisible else "item"
    case = Scenario(
        "demo",
        products,
        tuple(Resource(t, budget, capacity) for t in range(5, 12)),
        s,
        quantity_unit=unit,
    )
    return Engine(case, mode, terminal)


def run(e, d=0, q=0):
    return step(e, {"A": q}, {"A": d})


def rejected(e, action):
    try:
        e.submit_orders(action)
    except ValueError:
        return 1
    return 0


def cases():
    rows = []

    def test(case, field, expected, actual):
        diff = actual - expected
        rows.append(
            dict(
                case=case,
                field=field,
                expected=expected,
                actual=actual,
                difference=diff,
                status="PASS" if abs(diff) <= 1e-9 else "FAIL",
            )
        )

    def fields(label, obj, **expected):
        for k, v in expected.items():
            test(label, k, v, getattr(obj, k))

    a = run(fixture(80), 100)
    fields(
        "A 失销",
        a.flows[0],
        immediate_fulfillment=80,
        lost_sales=20,
        closing_backorders=0,
    )
    fields(
        "A 失销",
        a.money,
        realized_sales_revenue=800,
        realized_gross_margin=240,
        unrealized_gross_margin=60,
        economic_profit=240,
        operating_loss=60,
    )
    b = fixture(80, mode=BACK)
    fields("B 欠货", run(b, 100, 50).flows[0], new_backorders=20, closing_backorders=20)
    x = run(b, 40)
    fields(
        "B 欠货",
        x.flows[0],
        fulfilled_old_backorders=20,
        immediate_fulfillment=30,
        new_backorders=10,
        closing_backorders=10,
    )
    fields("B 欠货", x.money, realized_sales_revenue=500)
    test("B 欠货", "micro", 110 / 140, b.finalize()["micro_immediate_fill_rate"])
    order = Order("initial", "A", 4, 5, 50, 50)
    c = fixture(80, capacity=100, pipe=(order,))
    x = run(c, 10)
    fields(
        "C 部分收货",
        x.flows[0],
        received_quantity=20,
        deferred_quantity=30,
        closing_pipeline=30,
    )
    fields(
        "C 部分收货",
        x.money,
        variable_procurement_cost=0,
        opening_pipeline_value=350,
        opening_on_hand_value=560,
    )
    x = run(c, 40)
    fields(
        "C 重复延期",
        x.receipts[0],
        received=10,
        deferred=20,
        periods_late=1,
        delay_if_deferred=2,
    )
    x = run(c)
    fields(
        "C 重复延期",
        x.flows[0],
        received_quantity=20,
        closing_pipeline=0,
        closing_on_hand=80,
    )
    test("C 重复延期", "purchase", 0, c.finalize()["procurement_spending"])
    d = fixture()
    x = run(d, 0, 100)
    fields(
        "D 末期采购",
        x.money,
        variable_procurement_cost=700,
        closing_pipeline_value=700,
        economic_profit=0,
    )
    test("D 末期采购", "terminal", 0, d.finalize()["terminal_adjusted_economic_profit"])
    for q, bad in ((10, 1), (12, 0), (18, 0), (0, 0), (6, 1)):
        e = fixture(minimum_order_quantity=10, order_multiple=6)
        e.begin_period(5)
        test("E MOQ 和包装", f"reject_{q}", bad, rejected(e, {"A": q}))
    fields(
        "F 正常消耗",
        run(fixture(10, holding_cost=0.5), 4).money,
        holding_cost=3,
        economic_profit=9,
    )
    for lead in (1, 2, 3):
        e = fixture(lead_time=lead)
        for t in range(4):
            x = run(e, 0, 12 if t == 0 else 0)
            test(
                f"G{lead} 交期",
                f"receipt_{t}",
                12 if t == lead else 0,
                x.flows[0].received_quantity,
            )
    e = fixture(pipe=(Order("y", "A", 3, 6, 5, 4), Order("x", "A", 4, 5, 8, 8)))
    fields(
        "H 在途余量",
        run(e).flows[0],
        opening_pipeline=12,
        received_quantity=8,
        closing_pipeline=4,
    )
    fields(
        "H 在途余量",
        run(e).flows[0],
        opening_pipeline=4,
        received_quantity=4,
        closing_on_hand=12,
    )
    ps = (Product("A", 7, 10, unit_volume=3), Product("B", 2, 4))
    queue = (
        Order("a", "B", 4, 5, 3, 3),
        Order("c", "A", 4, 5, 1, 1),
        Order("b", "A", 4, 5, 2, 2),
    )
    for j, pipe in enumerate((queue, queue[::-1])):
        e = fixture((0, 0), ps=ps, pipe=pipe, capacity=4)
        x = step(e, {}, dict(A=0, B=0))
        test(
            "I FIFO 碎片",
            f"order_b_{j}",
            1,
            next(r.received for r in x.receipts if r.order.order_id == "b"),
        )
        test(
            "I FIFO 碎片",
            f"order_c_{j}",
            0,
            next(r.received for r in x.receipts if r.order.order_id == "c"),
        )
        test("I FIFO 碎片", f"B_{j}", 1, x.flows[1].received_quantity)
        test("I FIFO 碎片", f"volume_{j}", 4, x.audit.receipt_volume)
    e = fixture((0, 0), ps=ps, budget=8)
    e.begin_period(5)
    test("J 预算", "rejected", 1, rejected(e, dict(A=1, B=1)))
    test("K 原子性", "pending", 0, len(e.get_state().pipeline))
    test("K 原子性", "retry", 0, rejected(e, dict(B=4)))
    fields(
        "K 原子性", e.settle_period(dict(A=0, B=0)).money, variable_procurement_cost=8
    )
    e = fixture(0, mode=BACK, debt=1, backorder_cost=2)
    fields("L 准备", run(e, 3).money, backorder_penalty=8, economic_profit=-8)
    for k, v in dict(
        opening_reserve=9, ending_reserve=36, terminal_adjusted_economic_profit=-35
    ).items():
        test("L 准备", k, v, e.finalize()[k])
    e = fixture()
    x = step(e, {}, dict(A=0))
    fields("M 零需求", x.money, economic_profit=0, fixed_order_cost=0)
    test(
        "M 零需求",
        "undefined_micro",
        1,
        int(e.finalize()["micro_immediate_fill_rate"] is None),
    )
    e = fixture(0.75, is_divisible=True, order_multiple=0.25)
    fields(
        "N 连续量",
        run(e, 0.5, 1.25).flows[0],
        closing_on_hand=0.25,
        closing_pipeline=1.25,
        closing_inventory_position=1.5,
    )
    fields("N 连续量", run(e, 1.75).flows[0], received_quantity=1.25, lost_sales=0.25)
    e = fixture(10, terminal=Terminal(0.5, 0.75))
    run(e, 0, 4)
    test(
        "O 终值折减", "adjusted", -42, e.finalize()["terminal_adjusted_economic_profit"]
    )
    e = fixture(1, budget=7, fixed_order_cost=5, lost_sales_penalty=2)
    fields(
        "P 固定费与额外损失",
        run(e, 3, 1).money,
        variable_procurement_cost=7,
        fixed_order_cost=5,
        additional_lost_sales_penalty=4,
        economic_profit=-6,
        operating_loss=15,
    )
    e = fixture(4, holding_cost=1)
    run(e, 2, 4)
    run(e, 4)
    run(e, 1)
    test("Q 多期守恒", "closing", 1, e.get_state().on_hand[0])
    test("Q 多期守恒", "profit", 16, e.finalize()["economic_profit"])
    e = fixture()
    e.begin_period(5)
    try:
        e.settle_period({"A": 100})
    except RuntimeError:
        blocked = 1
    else:
        blocked = 0
    test("R 揭示时序", "before_submit_blocked", 1, blocked)
    e = fixture(0, mode=BACK, terminal=Terminal(terminal_backorder_reserve=4))
    run(e, 3)
    test(
        "S 自定义准备",
        "adjusted",
        -12,
        e.finalize()["terminal_adjusted_economic_profit"],
    )
    e = fixture(
        0,
        pipe=(Order("early", "A", 1, 5, 3, 3), Order("later", "A", 3, 5, 3, 3)),
        capacity=4,
    )
    x = run(e)
    test("T 先下单先收", "early", 3, x.receipts[0].received)
    test("T 先下单先收", "later", 1, x.receipts[1].received)
    return rows


if __name__ == "__main__":
    rows = cases()
    save("hand_calculation_cases.csv", rows)
    print(
        len(set(x["case"] for x in rows)),
        len(rows),
        [r for r in rows if r["status"] != "PASS"],
    )
    if any(r["status"] == "FAIL" for r in rows):
        raise SystemExit(1)
