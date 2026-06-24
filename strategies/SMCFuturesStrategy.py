"""
SMCFuturesStrategy — OKX BTC/ETH/XAU Perpetual Futures
========================================================

Katmanlar:
  1. Teknik base     : EMA crossover, RSI, MACD, ATR, CVD (5m)
  2. SMC yapısı      : BOS/CHoCH, FVG, Order Block (smartmoneyconcepts)
  3. MTF bias        : 1h + 4h EMA trend yönü (informative pairs)
  4. Derivatives     : Funding rate (OKX REST), OI, L/S oranı (OKX free)
  5. Kaldıraç        : Funding+OI+LS bazlı dinamik — BTC/ETH max 10x, XAU max 5x

Execution:
  custom_config.execution_mode = "auto"  → direkt emir
  custom_config.execution_mode = "semi"  → Telegram alert + /forcebuy

Notlar:
  - Funding rate / OI / L/S → live/dry_run'da çalışır, backtest'te nötr (0)
  - XAU: London/NY saatleri dışında entry filtresi aktif
  - Lookahead bias: tüm pivot hesapları shift(1) ile geçmiş bara bağlı
"""

from freqtrade.strategy import IStrategy, IntParameter, DecimalParameter
from freqtrade.enums import RunMode
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict
import requests
import logging

logger = logging.getLogger(__name__)

# smartmoneyconcepts pip paketi — pip install smartmoneyconcepts
try:
    import smartmoneyconcepts.smc as smc
    SMC_AVAILABLE = True
except ImportError:
    SMC_AVAILABLE = False
    logger.warning("smartmoneyconcepts paketi yüklü değil. pip install smartmoneyconcepts")


class SMCFuturesStrategy(IStrategy):

    INTERFACE_VERSION = 3
    can_short = True

    # ── ROI ──────────────────────────────────────────────────────────────────
    minimal_roi = {
        "0":   0.08,
        "30":  0.05,
        "60":  0.03,
        "120": 0.02,
    }

    stoploss = -0.05
    trailing_stop = True
    trailing_stop_positive = 0.025
    trailing_stop_positive_offset = 0.045
    trailing_only_offset_is_reached = True

    timeframe = "5m"
    startup_candle_count = 250  # SMC pivot için yeterli geçmiş

    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    # ── Optimize edilebilir parametreler ─────────────────────────────────────
    ema_fast = IntParameter(8, 30, default=20, space="buy", optimize=True)
    ema_slow = IntParameter(40, 100, default=55, space="buy", optimize=True)

    rsi_entry_long  = IntParameter(25, 50, default=40, space="buy",  optimize=True)
    rsi_entry_short = IntParameter(50, 75, default=60, space="sell", optimize=True)
    rsi_exit_long   = IntParameter(65, 85, default=75, space="sell", optimize=True)
    rsi_exit_short  = IntParameter(15, 35, default=25, space="buy",  optimize=True)

    # Funding eşikleri
    funding_high    = DecimalParameter(0.0001, 0.0008, default=0.0003, decimals=4, space="buy", optimize=True)
    funding_extreme = DecimalParameter(0.0005, 0.0020, default=0.0010, decimals=4, space="buy", optimize=True)

    # SMC pivot lookback
    swing_lookback = IntParameter(5, 20, default=10, space="buy", optimize=False)

    # ── Class-level cache ────────────────────────────────────────────────────
    _funding_cache: Dict[str, float] = {}
    _oi_cache:      Dict[str, float] = {}   # open interest (coin cinsinden)
    _ls_cache:      Dict[str, float] = {}   # long/short ratio
    _last_alert:    Dict[str, datetime] = {}

    PAIRS = ["BTC/USDT:USDT", "ETH/USDT:USDT", "XAU/USDT:USDT"]
    ALERT_COOLDOWN = 300  # saniye

    # ── XAU saatlik filtre (London 08:00 + NY 13:00 UTC açılışları çevresi) ─
    XAU_ACTIVE_HOURS = list(range(7, 22))  # 07:00–21:59 UTC

    # =========================================================================
    # INFORMATIVE PAIRS — 1h ve 4h MTF bias
    # =========================================================================
    def informative_pairs(self):
        pairs = []
        for pair in self.PAIRS:
            pairs.append((pair, "1h"))
            pairs.append((pair, "4h"))
        return pairs

    # =========================================================================
    # GÖSTERGELER
    # =========================================================================
    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        pair = metadata['pair']

        # ── EMA ──────────────────────────────────────────────────────────────
        for p in self.ema_fast.range:
            dataframe[f'ema_fast_{p}'] = dataframe['close'].ewm(span=p, adjust=False).mean()
        for p in self.ema_slow.range:
            dataframe[f'ema_slow_{p}'] = dataframe['close'].ewm(span=p, adjust=False).mean()

        # ── RSI (Wilder) ──────────────────────────────────────────────────────
        delta  = dataframe['close'].diff()
        gain   = delta.clip(lower=0)
        loss   = (-delta).clip(lower=0)
        avg_g  = gain.ewm(com=13, adjust=False).mean()
        avg_l  = loss.ewm(com=13, adjust=False).mean()
        rs     = avg_g / avg_l.replace(0, np.nan)
        dataframe['rsi'] = (100 - (100 / (1 + rs))).fillna(50)

        # ── MACD (12,26,9) ────────────────────────────────────────────────────
        ema12 = dataframe['close'].ewm(span=12, adjust=False).mean()
        ema26 = dataframe['close'].ewm(span=26, adjust=False).mean()
        dataframe['macd']      = ema12 - ema26
        dataframe['macd_sig']  = dataframe['macd'].ewm(span=9, adjust=False).mean()
        dataframe['macd_hist'] = dataframe['macd'] - dataframe['macd_sig']

        # ── ATR ───────────────────────────────────────────────────────────────
        hl  = dataframe['high'] - dataframe['low']
        hc  = (dataframe['high'] - dataframe['close'].shift()).abs()
        lc  = (dataframe['low']  - dataframe['close'].shift()).abs()
        tr  = pd.concat([hl, hc, lc], axis=1).max(axis=1)
        dataframe['atr'] = tr.ewm(com=13, adjust=False).mean()

        # ── CVD (Cumulative Volume Delta) ─────────────────────────────────────
        buy_vol  = dataframe['volume'].where(dataframe['close'] >= dataframe['open'], 0)
        sell_vol = dataframe['volume'].where(dataframe['close'] < dataframe['open'], 0)
        dataframe['cvd'] = (buy_vol - sell_vol).cumsum()
        dataframe['cvd_ma'] = dataframe['cvd'].rolling(20).mean()

        # ── Volume MA ─────────────────────────────────────────────────────────
        dataframe['vol_ma'] = dataframe['volume'].rolling(20).mean()

        # ── MTF bias: 1h + 4h EMA ─────────────────────────────────────────────
        col1h_fast = f'ema_fast_{self.ema_fast.value}_1h'
        col1h_slow = f'ema_slow_{self.ema_slow.value}_1h'
        col4h_fast = f'ema_fast_{self.ema_fast.value}_4h'
        col4h_slow = f'ema_slow_{self.ema_slow.value}_4h'

        # 1h informative — .copy() ile SettingWithCopyWarning önlenir
        inf1h = self.dp.get_pair_dataframe(pair, '1h').copy()
        if len(inf1h) > 0:
            inf1h[col1h_fast] = inf1h['close'].ewm(span=self.ema_fast.value, adjust=False).mean()
            inf1h[col1h_slow] = inf1h['close'].ewm(span=self.ema_slow.value, adjust=False).mean()
            dataframe = pd.merge_asof(
                dataframe, inf1h[['date', col1h_fast, col1h_slow]],
                on='date', direction='backward'
            )
        else:
            dataframe[col1h_fast] = np.nan
            dataframe[col1h_slow] = np.nan

        # 4h informative
        inf4h = self.dp.get_pair_dataframe(pair, '4h').copy()
        if len(inf4h) > 0:
            inf4h[col4h_fast] = inf4h['close'].ewm(span=self.ema_fast.value, adjust=False).mean()
            inf4h[col4h_slow] = inf4h['close'].ewm(span=self.ema_slow.value, adjust=False).mean()
            dataframe = pd.merge_asof(
                dataframe, inf4h[['date', col4h_fast, col4h_slow]],
                on='date', direction='backward'
            )
        else:
            dataframe[col4h_fast] = np.nan
            dataframe[col4h_slow] = np.nan

        # MTF bias sinyali: 1h ve 4h her ikisi de aynı yönde mi?
        dataframe['mtf_bullish'] = (
            (dataframe[col1h_fast] > dataframe[col1h_slow]) &
            (dataframe[col4h_fast] > dataframe[col4h_slow])
        ).fillna(False)
        dataframe['mtf_bearish'] = (
            (dataframe[col1h_fast] < dataframe[col1h_slow]) &
            (dataframe[col4h_fast] < dataframe[col4h_slow])
        ).fillna(False)

        # ── SMC: BOS / CHoCH / FVG / Order Block ─────────────────────────────
        if SMC_AVAILABLE and len(dataframe) > self.swing_lookback.value * 3:
            try:
                swing_hl  = smc.swing_highs_lows(dataframe, swing_length=self.swing_lookback.value)
                bos_choch = smc.bos_choch(dataframe, swing_hl, close_break=True)
                fvg_data  = smc.fvg(dataframe)
                ob_data   = smc.ob(dataframe, swing_hl)

                # BOS/CHoCH — shift(1) ile lookahead koruması
                dataframe['bos_bull']   = bos_choch['BOS'].shift(1).fillna(0).eq(1)
                dataframe['bos_bear']   = bos_choch['BOS'].shift(1).fillna(0).eq(-1)
                dataframe['choch_bull'] = bos_choch['CHOCH'].shift(1).fillna(0).eq(1)
                dataframe['choch_bear'] = bos_choch['CHOCH'].shift(1).fillna(0).eq(-1)

                # FVG — boşluk bölgesi tespiti
                dataframe['fvg_bull'] = fvg_data['FVG'].shift(1).fillna(0).eq(1)
                dataframe['fvg_bear'] = fvg_data['FVG'].shift(1).fillna(0).eq(-1)

                # Order Block
                dataframe['ob_bull'] = ob_data['OB'].shift(1).fillna(0).eq(1)
                dataframe['ob_bear'] = ob_data['OB'].shift(1).fillna(0).eq(-1)

            except Exception as e:
                logger.warning(f"SMC hesaplama hatası ({pair}): {e}")
                for col in ['bos_bull','bos_bear','choch_bull','choch_bear',
                            'fvg_bull','fvg_bear','ob_bull','ob_bear']:
                    dataframe[col] = False
        else:
            for col in ['bos_bull','bos_bear','choch_bull','choch_bear',
                        'fvg_bull','fvg_bear','ob_bull','ob_bear']:
                dataframe[col] = False

        # ── Derivatives verisi (live cache'den) ───────────────────────────────
        dataframe['funding_rate'] = self.__class__._funding_cache.get(pair, 0.0)
        dataframe['oi']           = self.__class__._oi_cache.get(pair, 0.0)
        dataframe['ls_ratio']     = self.__class__._ls_cache.get(pair, 1.0)

        # ── XAU saat filtresi ─────────────────────────────────────────────────
        if 'XAU' in pair:
            dataframe['xau_active'] = dataframe['date'].dt.hour.isin(self.XAU_ACTIVE_HOURS)
        else:
            dataframe['xau_active'] = True

        return dataframe

    # =========================================================================
    # GİRİŞ SİNYALLERİ
    # =========================================================================
    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        ema_f   = dataframe[f'ema_fast_{self.ema_fast.value}']
        ema_s   = dataframe[f'ema_slow_{self.ema_slow.value}']
        funding = dataframe['funding_rate']
        ls      = dataframe['ls_ratio']

        # ── Temel trend filtresi ──────────────────────────────────────────────
        ema_cross_long  = (ema_f > ema_s) & (ema_f.shift(1) <= ema_s.shift(1))
        ema_cross_short = (ema_f < ema_s) & (ema_f.shift(1) >= ema_s.shift(1))

        # ── SMC yapı sinyali — BOS veya CHoCH teyidi ────────────────────────
        smc_long  = dataframe['bos_bull']  | dataframe['choch_bull'] | dataframe['fvg_bull']
        smc_short = dataframe['bos_bear']  | dataframe['choch_bear'] | dataframe['fvg_bear']

        # ── L/S ratio filtresi ────────────────────────────────────────────────
        # ls > 3 = aşırı long kalabalık → long'a dikkat
        # ls < 0.5 = aşırı short kalabalık → short'a dikkat
        ls_ok_long  = ls < 3.0
        ls_ok_short = ls > 0.5

        # ── LONG giriş ────────────────────────────────────────────────────────
        long_cond = (
            (ema_cross_long | smc_long) &
            dataframe['mtf_bullish'] &
            (dataframe['rsi'] > self.rsi_entry_long.value) &
            (dataframe['rsi'] < 68) &
            (dataframe['macd_hist'] > 0) &
            (dataframe['volume'] > dataframe['vol_ma'] * 1.1) &
            (dataframe['cvd'] > dataframe['cvd_ma']) &
            ls_ok_long &
            (funding < self.funding_extreme.value) &
            dataframe['xau_active']
        )

        # ── SHORT giriş ───────────────────────────────────────────────────────
        short_cond = (
            (ema_cross_short | smc_short) &
            dataframe['mtf_bearish'] &
            (dataframe['rsi'] < self.rsi_entry_short.value) &
            (dataframe['rsi'] > 32) &
            (dataframe['macd_hist'] < 0) &
            (dataframe['volume'] > dataframe['vol_ma'] * 1.1) &
            (dataframe['cvd'] < dataframe['cvd_ma']) &
            ls_ok_short &
            (funding > -self.funding_extreme.value) &
            dataframe['xau_active']
        )

        dataframe.loc[long_cond,  ['enter_long',  'enter_tag']] = [1, 'smc_long']
        dataframe.loc[short_cond, ['enter_short', 'enter_tag']] = [1, 'smc_short']

        return dataframe

    # =========================================================================
    # ÇIKIŞ SİNYALLERİ
    # =========================================================================
    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        ema_f = dataframe[f'ema_fast_{self.ema_fast.value}']
        ema_s = dataframe[f'ema_slow_{self.ema_slow.value}']

        # CHoCH karşı yönde = güçlü çıkış sinyali
        dataframe.loc[
            (ema_f < ema_s) |
            (dataframe['rsi'] > self.rsi_exit_long.value) |
            dataframe['choch_bear'],
            ['exit_long', 'exit_tag']
        ] = [1, 'exit_long']

        dataframe.loc[
            (ema_f > ema_s) |
            (dataframe['rsi'] < self.rsi_exit_short.value) |
            dataframe['choch_bull'],
            ['exit_short', 'exit_tag']
        ] = [1, 'exit_short']

        return dataframe

    # =========================================================================
    # DİNAMİK KALDIRAÇ
    # =========================================================================
    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str,
                 side: str) -> float:
        """
        Funding + L/S oranı bazlı kaldıraç.
        XAU max 5x, BTC/ETH max 10x.
        """
        cfg = self.config.get('custom_config', {})
        is_xau    = 'XAU' in pair
        hard_max  = cfg.get('max_leverage_xau', 5) if is_xau else cfg.get('max_leverage_crypto', 10)
        base      = 3.0 if is_xau else 5.0

        funding   = self.__class__._funding_cache.get(pair, 0.0)
        ls        = self.__class__._ls_cache.get(pair, 1.0)
        abs_f     = abs(funding)

        # Funding bazlı çarpan
        if abs_f >= self.funding_extreme.value:
            mult = 0.3
        elif abs_f >= self.funding_high.value:
            mult = 0.6
        else:
            mult = 1.0

        # Funding yönü pozisyon yönüyle çakışıyorsa ceza
        if (funding > self.funding_high.value and side == 'long') or \
           (funding < -self.funding_high.value and side == 'short'):
            mult *= 0.75

        # L/S aşırıya kaçıyorsa kaldıracı düşür
        if (ls > 2.5 and side == 'long') or (ls < 0.6 and side == 'short'):
            mult *= 0.7

        final = round(base * mult, 1)
        final = max(1.0, min(final, hard_max))

        logger.info(
            f"[LEV] {pair} | side={side} | funding={funding:.5f} "
            f"| ls={ls:.2f} | mult={mult:.2f} | final={final}x"
        )
        return final

    # =========================================================================
    # AUTO / SEMI-AUTO
    # =========================================================================
    def confirm_trade_entry(self, pair: str, order_type: str, amount: float,
                            rate: float, time_in_force: str, current_time: datetime,
                            entry_tag: str, side: str, **kwargs) -> bool:
        mode = self._execution_mode()

        if mode == "semi":
            key  = f"{pair}_{side}"
            last = self.__class__._last_alert.get(key)
            if last is None or (current_time - last).total_seconds() > self.ALERT_COOLDOWN:
                self.__class__._last_alert[key] = current_time
                funding = self.__class__._funding_cache.get(pair, 0.0)
                ls      = self.__class__._ls_cache.get(pair, 1.0)
                self.dp.send_msg(
                    f"🔔 *YENİ SİNYAL*\n"
                    f"Parite  : `{pair}`\n"
                    f"Yön     : {'🟢 LONG' if side == 'long' else '🔴 SHORT'}\n"
                    f"Fiyat   : `{rate:.4f} USDT`\n"
                    f"Funding : `{funding:.6f}`\n"
                    f"L/S     : `{ls:.2f}`\n"
                    f"Tag     : `{entry_tag}`\n\n"
                    f"✅ Onay: `/forcebuy {pair}`"
                )
            return False

        return True

    # =========================================================================
    # DERIVATIVES VERİSİ GÜNCELLEME (live/dry_run)
    # =========================================================================
    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        if not self.dp or self.dp.runmode not in (RunMode.LIVE, RunMode.DRY_RUN):
            return

        for pair in self.PAIRS:
            try:
                # ── Funding rate (OKX public REST) ────────────────────────────
                fr = self._fetch_funding_rate(pair)
                self.__class__._funding_cache[pair] = fr

                # ── Open interest (OKX public REST) ──────────────────────────
                oi = self._fetch_open_interest(pair)
                self.__class__._oi_cache[pair] = oi

                # ── Long/Short ratio (OKX public REST) ───────────────────────
                ls = self._fetch_ls_ratio(pair)
                self.__class__._ls_cache[pair] = ls

                logger.debug(
                    f"[DATA] {pair} | funding={fr:.6f} | OI={oi:.0f} | L/S={ls:.3f}"
                )

            except Exception as e:
                logger.error(f"[DATA ERROR] {pair}: {e}")

    # =========================================================================
    # YARDIMCI METODLAR
    # =========================================================================
    def _fetch_funding_rate(self, pair: str) -> float:
        """OKX public REST — current funding rate. Auth gerektirmez."""
        try:
            inst_id = pair.replace('/', '-').replace(':USDT', '-SWAP')
            url = f"https://www.okx.com/api/v5/public/funding-rate?instId={inst_id}"
            r   = requests.get(url, timeout=5)
            data = r.json().get('data', [])
            if data:
                return float(data[0].get('fundingRate', 0.0))
        except Exception as e:
            logger.warning(f"Funding rate alınamadı ({pair}): {e}")
        return 0.0

    def _fetch_open_interest(self, pair: str) -> float:
        """OKX public REST — auth gerektirmez."""
        try:
            inst_id = pair.replace('/', '-').replace(':USDT', '-SWAP')
            url = f"https://www.okx.com/api/v5/public/open-interest?instType=SWAP&instId={inst_id}"
            r   = requests.get(url, timeout=5)
            data = r.json().get('data', [])
            if data:
                return float(data[0].get('oiCcy', 0))
        except Exception as e:
            logger.warning(f"OI alınamadı ({pair}): {e}")
        return 0.0

    def _fetch_ls_ratio(self, pair: str) -> float:
        """OKX public REST — long/short account ratio. Auth gerektirmez.

        OKX API response: data = [[ts, longShortRatio], ...]
        longShortRatio is already the longs/shorts ratio — no division needed.
        """
        try:
            ccy = pair.split('/')[0]
            url = (
                f"https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio"
                f"?ccy={ccy}&period=5m"
            )
            r    = requests.get(url, timeout=5)
            data = r.json().get('data', [])
            if data:
                return round(float(data[0][1]), 4)
        except Exception as e:
            logger.warning(f"L/S ratio alınamadı ({pair}): {e}")
        return 1.0  # nötr

    def _execution_mode(self) -> str:
        try:
            return self.config.get('custom_config', {}).get('execution_mode', 'auto').lower()
        except Exception:
            return 'auto'
