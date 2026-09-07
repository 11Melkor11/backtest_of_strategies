import pandas as pd
import numpy as np
from typing import Optional


class BaseStrategy:
    """Базовый класс для всех стратегий"""

    def __init__(self, name: str = "Base Strategy"):
        self.name = name
        self.parameters = {}

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Генерирует торговые сигналы

        Args:
            data: DataFrame с OHLCV данными

        Returns:
            DataFrame с сигналами
        """
        raise NotImplementedError("Method generate_signals must be implemented")

    def set_parameters(self, **kwargs):
        """Устанавливает параметры стратегии"""
        self.parameters.update(kwargs)

    def calculate_risk_per_trade(self, data: pd.DataFrame, index: int) -> float:
        """
        Рассчитывает риск на сделку для конкретного момента времени

        Args:
            data: DataFrame с данными
            index: Индекс текущей свечи

        Returns:
            Риск на сделку (доля от капитала)
        """
        return self.parameters.get('base_risk_per_trade', 0.02)

    def stop_loss(self, price: float, signal: str) -> Optional[float]:
        """
        Рассчитывает цену стоп-лосса

        Args:
            price: Текущая цена
            signal: Тип сигнала ('long' или 'short')

        Returns:
            Цена стоп-лосса или None
        """
        raise NotImplementedError("Method stop_loss must be implemented")

    def take_profit(self, price: float, signal: str) -> Optional[float]:
        """
        Рассчитывает цену тейк-профита

        Args:
            price: Текущая цена
            signal: Тип сигнала ('long' или 'short')

        Returns:
            Цена тейк-профита или None
        """
        raise NotImplementedError("Method take_profit must be implemented")