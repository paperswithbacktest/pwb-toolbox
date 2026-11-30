from ..engine import bind as _bind_engine
from ..engine import name as engine_name

# The engine every class below is built on: Tradewind by default, backtrader when
# ``pwb_toolbox.engine.select("backtrader")`` or ``PWB_ENGINE=backtrader`` said so
# before this import. A strategy that needs ``bt`` takes it from here
# (``from pwb_toolbox.backtesting import bt``) and runs on whichever was chosen.
# On Tradewind the name ``backtrader`` is aliased to it (pwb_toolbox.engine.bind).
bt = _bind_engine()

from .base_strategy import BaseStrategy
from .commission import (
    get_commissions,
    get_cost_breakdown,
    get_cost_schedules,
    equity_symbols,
    currency_symbols,
    cost_classes,
    cost_sources,
    roll_half_spread,
    measured_half_spread,
    load_cost_params,
    Cost,
    SpreadImpactCommission,
    load_lambda_params,
    SOURCE_MEASURED,
    SOURCE_EXTRAPOLATED,
    SOURCE_ROLL,
    SOURCE_DEFAULT,
    EQUITY_REPOS,
    FUTURES_PARAMS_REPO,
    FOREX_PARAMS_REPO,
    CRYPTO_PARAMS_REPO,
    futures_root,
)
from .option_costs import (
    OPTIONS_PARAMS_REPO,
    OptionCost,
    OptionsCostModel,
    load_options_cost_model,
    options_half_spread,
    options_cost_breakdown,
    option_volume_tier,
)
from .backtest_engine import (
    run_strategy,
    generate_sensitivity_results,
    FundingAudit,
    TARGET_GROSS,
    MAX_LEVERAGE,
    MARGIN_TOLERANCE,
    DEBIT_TOLERANCE,
)
from .futures_run import futures_signal_closes
from .optimization_engine import optimize_strategy_ga
from .indicators import CrossSectionalQuantileSignal, SigmoidLongCompositeIndicator
from .portfolio import run_portfolio, generate_reports
from .strategies import (
    DailyEqualWeightPortfolio,
    DailyLeveragePortfolio,
    EqualWeightEntryExitPortfolio,
    DynamicEqualWeightPortfolio,
    MonthlyLongShortPortfolio,
    MonthlyLongShortQuantilePortfolio,
    MonthlyRankedEqualWeightPortfolio,
    QuarterlyTopMomentumPortfolio,
    RollingSemesterLongShortPortfolio,
    WeeklyLongShortDecilePortfolio,
    WeightedAllocationPortfolio,
)
from .universe import get_most_liquid_symbols, get_least_volatile_symbols
