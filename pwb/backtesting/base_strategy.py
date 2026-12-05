from tqdm import tqdm

from ..engine import load as _load_engine

bt = _load_engine()  # Tradewind by default, backtrader on request; see pwb.engine


class BaseStrategy(bt.Strategy):
    """Base strategy providing progress logging utilities."""

    params = (("total_days", 0),)

    def __init__(self):
        super().__init__()
        self.pbar = tqdm(total=self.params.total_days)
        self.log_data = []

    def is_tradable(self, data):
        """Return True if the instrument has a price and it is not constant.

        Before a symbol's first real bar ``run_strategy`` gives its feed no
        price (NaN, see ``leading_fill``); ``NaN != NaN`` is true, so the
        test of a flat line alone would call it tradable.
        """
        if len(data.close) < 3:
            return False
        now, before = data.close[0], data.close[-2]
        if now != now or before != before:  # NaN: no price yet
            return False
        return now != before

    def is_listed(self, data):
        """Whether the instrument has a price on this bar.

        ``run_strategy`` answers from each symbol's first real bar, under
        either ``leading_fill``; outside it, this reads the feed: a NaN close
        is a bar before the first one.
        """
        price = data.close[0]
        return price == price

    def is_member(self, data):
        """Whether the instrument belongs to the strategy's universe on this bar.

        Always ``True`` here. ``run_strategy`` answers ``False`` for a name a
        point-in-time universe (``"sp500"``, ``"liquid1000"``) brought in, on
        the bars it is not a member: a screen that skips those names forms its
        book among the members of the day, as the papers do.
        """
        return True

    def next(self):
        """Update progress bar and log current value."""
        self.pbar.update(1)
        self.log_data.append(
            {
                "date": self.datas[0].datetime.date(0).isoformat(),
                "value": self.broker.getvalue(),
            }
        )

    def get_latest_positions(self):
        """Get a dictionary of the latest positions."""
        return {data._name: self.broker.getposition(data).size for data in self.datas}
