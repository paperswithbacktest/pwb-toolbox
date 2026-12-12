"""Strategies of ``test_decision_time.py``, in a module of their own.

The ``execution`` check reads the whole file a strategy class is defined in
(``lookahead.strategy_source``) for calls to ``load_dataset``/``get_pricing``:
the test module makes such calls itself, these strategies only where they mean to.
"""

from pwb.backtesting import BaseStrategy


class _BuyOnce(BaseStrategy):
    params = (("indicator_cls", None), ("indicator_kwargs", {}), ("on", 5))

    def __init__(self):
        super().__init__()
        self.pbar.disable = True
        self.signal_close = None
        self.fills = []
        self.rejected = 0

    def notify_order(self, order):
        if order.status == order.Completed:
            self.fills.append(order.executed.price)
        elif order.status == order.Rejected:
            self.rejected += 1

    def next(self):
        super().next()
        if len(self) == self.p.on:
            self.signal_close = float(self.datas[0].close[0])
            self.order_target_percent(self.datas[0], target=0.5)
