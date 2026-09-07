import pandas as pd
import pandas_ta as ta
from typing import Optional, Dict


class DoubleEMAStrategy:
    """Стратегия на пересечении двух EMA"""

    def __init__(self,
                 fast_period: int = 7,
                 slow_period: int = 21,
                 take_profit_pct: float = 0.025,  # 2.5%
                 stop_loss_pct: float = 0.005):  # 0.5%
        """
        Инициализация стратегии

        Args:
            fast_period: Период быстрой EMA
            slow_period: Период медленной EMA
            take_profit_pct: Процент тейк-профита
            stop_loss_pct: Процент стоп-лосса
        """
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.take_profit_pct = take_profit_pct
        self.stop_loss_pct = stop_loss_pct
        self.prices = []
        self.has_open_position = False

    def take_profit(self, price: float, signal: str) -> Optional[float]:
        """Рассчитывает цену тейк-профита"""
        if signal == 'long':
            take_profit = price * (1 + self.take_profit_pct)
        elif signal == 'short':
            take_profit = price * (1 - self.take_profit_pct)
        else:
            return None

        return round(take_profit, 2)

    def stop_loss(self, price: float, signal: str) -> Optional[float]:
        """Рассчитывает цену стоп-лосса"""
        if signal == 'long':
            stop_loss = price * (1 - self.stop_loss_pct)
        elif signal == 'short':
            stop_loss = price * (1 + self.stop_loss_pct)
        else:
            return None

        return round(stop_loss, 2)

    def on_position_closed(self):
        """Вызывается когда позиция закрыта"""
        self.has_open_position = False

    def signal_generator(self, price: float, kline_index: int) -> Optional[Dict]:
        """
        Генерирует торговые сигналы

        Args:
            price: Текущая цена
            kline_index: Индекс свечи

        Returns:
            Словарь с позицией или None
        """
        self.prices.append(price)

        # Если уже есть открытая позиция, не генерируем новые сигналы
        if self.has_open_position:
            return None

        # Нужно достаточно данных для расчета EMA
        if len(self.prices) <= self.slow_period:
            return None

        # Рассчитываем EMA
        slow_ema = ta.ema(pd.Series(self.prices), length=self.slow_period)
        fast_ema = ta.ema(pd.Series(self.prices), length=self.fast_period)

        last_slow_ema = round(slow_ema.iloc[-1], 2)
        last_fast_ema = round(fast_ema.iloc[-1], 2)

        # Быстрая EMA выше медленной - сигнал на лонг
        if last_fast_ema > last_slow_ema:
            signal = 'long'
            position = {
                'signal': signal,
                'take_profit': self.take_profit(price, signal),
                'stop_loss': self.stop_loss(price, signal),
                'enter_price': price,
                'kline_index': kline_index
            }
            self.has_open_position = True
            return position

        # Быстрая EMA ниже медленной - сигнал на шорт
        elif last_fast_ema < last_slow_ema:
            signal = 'short'
            position = {
                'signal': signal,
                'take_profit': self.take_profit(price, signal),
                'stop_loss': self.stop_loss(price, signal),
                'enter_price': price,
                'kline_index': kline_index
            }
            self.has_open_position = True
            return position

        return None

# 📊 РЕЗУЛЬТАТЫ БЭКТЕСТА
# ============================================================
# 📈 Анализ лонг-сделок:
#
# 📊 Результаты анализа сделок:
# Всего сделок: 268
# Win Rate: 17.54%
# Profit Factor: 1.03
# Sharpe Ratio: 13.44
# Calmar Ratio: 0.68
# Omega Ratio: 1.05
# Max Drawdown: -18167.13 (-108.47%)
# 📈 Общий профит: 2440.24
#
#
# 📉 Анализ шорт-сделок:
#
# 📊 Результаты анализа сделок:
# Всего сделок: 281
# Win Rate: 18.86%
# Profit Factor: 1.19
# Sharpe Ratio: 40.35
# Calmar Ratio: 15.29
# Omega Ratio: 1.16
# Max Drawdown: -7523.85 (-30.95%)
# 📈 Общий профит: 15563.48
#
#
# 📊 Общая статистика:
# Всего сделок: 549 (268 лонгов + 281 шортов)
# Sharpe Ratio: 27.46
# Calmar Ratio: 11.69
# Omega Ratio: 1.11
#
# 📈 Дополнительная статистика:
# Начальный капитал: $10,000.00
# Конечный капитал: $28,003.72
# Общая доходность: 180.04%