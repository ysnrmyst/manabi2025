#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
データ処理ユーティリティ
Code2のノウハウを活かした軽量化データ処理
"""

import pandas as pd
import numpy as np
import os
import warnings
from typing import Tuple, Optional, Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

class DataLoader:
    """軽量化データローダークラス"""
    
    def __init__(self, config):
        self.config = config
        self.train_df = None
        self.test_df = None
        self.enhanced_features = None
        self.scalers = {}
        
        print("📂 軽量化データローダー初期化完了")
    
    def load_data(self) -> bool:
        """データ読み込み"""
        
        print("\n📂 データ読み込み開始...")
        
        try:
            # 基本データ読み込み
            train_path = self.config.get_data_path(self.config.TRAIN_FILE)
            test_path = self.config.get_data_path(self.config.TEST_FILE)
            
            if not os.path.exists(train_path):
                print(f"    ❌ 訓練データが見つかりません: {train_path}")
                return False
            
            self.train_df = pd.read_csv(train_path)
            print(f"    ✅ 訓練データ: {self.train_df.shape}")
            
            if os.path.exists(test_path):
                self.test_df = pd.read_csv(test_path)
                print(f"    ✅ テストデータ: {self.test_df.shape}")
            else:
                print(f"    ⚠️ テストデータが見つかりません: {test_path}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return False
    
    def prepare_period_data(self, period: int) -> Tuple[pd.DataFrame, pd.Series]:
        """期間別データ準備"""
        
        if self.enhanced_features is None:
            print("    ❌ 特徴量が準備されていません")
            return None, None
        
        # 期間別データ抽出
        train_data = self.enhanced_features[
            self.enhanced_features.get(f'train_term_{period}', 0) == 1
        ].copy()
        
        if train_data.empty:
            print(f"    ❌ 期間{period}の訓練データが見つかりません")
            return None, None
        
        # 特徴量とターゲット分離
        feature_cols = [col for col in train_data.columns 
                       if col not in ['y'] + [f'train_term_{i}' for i in range(1, 7)]]
        
        X = train_data[feature_cols].fillna(0)
        y = train_data['y']
        
        print(f"    📊 期間{period}: {X.shape}, ターゲット比率={y.mean():.3f}")
        
        return X, y
    
    def split_data(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """データ分割（データリーク修正版）"""
        
        X_train, X_val, y_train, y_val = train_test_split(
            X, y,
            test_size=self.config.VALIDATION_SIZE,
            random_state=self.config.RANDOM_STATE,
            stratify=y
        )
        
        return X_train, X_val, y_train, y_val
    
    def apply_preprocessing(self, X_train: pd.DataFrame, y_train: pd.Series, 
                          period: int) -> Tuple[pd.DataFrame, pd.Series]:
        """前処理適用（学習データのみ）"""
        
        # スケーリング
        scaler = RobustScaler(quantile_range=self.config.SCALER_QUANTILE_RANGE)
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        
        # スケーラー保存
        self.scalers[f'period_{period}'] = scaler
        
        # SMOTE（軽量化版）
        original_ratio = y_train.mean()
        target_ratio = self.config.SMOTE_TARGET_RATIO
        
        if original_ratio < target_ratio:
            smote = SMOTE(
                sampling_strategy=target_ratio / (1 - target_ratio),
                random_state=self.config.RANDOM_STATE,
                k_neighbors=min(self.config.SMOTE_K_NEIGHBORS, int(y_train.sum()) - 1)
            )
            X_resampled, y_resampled = smote.fit_resample(X_train_scaled, y_train)
        else:
            X_resampled, y_resampled = X_train_scaled, y_train
        
        print(f"    🔄 前処理完了: {X_resampled.shape}, ターゲット比率={y_resampled.mean():.3f}")
        
        return X_resampled, y_resampled
    
    def apply_validation_scaling(self, X_val: pd.DataFrame, period: int) -> pd.DataFrame:
        """検証データ用スケーリング"""
        
        if f'period_{period}' not in self.scalers:
            print(f"    ❌ 期間{period}のスケーラーが見つかりません")
            return X_val
        
        scaler = self.scalers[f'period_{period}']
        X_val_scaled = pd.DataFrame(
            scaler.transform(X_val),
            columns=X_val.columns,
            index=X_val.index
        )
        
        return X_val_scaled
    
    def get_test_data(self, period: int) -> Optional[pd.DataFrame]:
        """テストデータ取得"""
        
        if self.enhanced_features is None or self.test_df is None:
            return None
        
        # テストデータに期間フラグを追加（仮想的）
        test_data = self.enhanced_features[
            self.enhanced_features.index >= len(self.train_df)
        ].copy()
        
        if test_data.empty:
            return None
        
        # 特徴量のみ抽出
        feature_cols = [col for col in test_data.columns 
                       if col not in ['y'] + [f'train_term_{i}' for i in range(1, 7)]]
        
        X_test = test_data[feature_cols].fillna(0)
        
        return X_test
    
    def save_intermediate_data(self, filename: str, data: pd.DataFrame) -> bool:
        """中間データ保存"""
        
        if not self.config.SAVE_INTERMEDIATE:
            return True
        
        try:
            output_path = self.config.get_feature_path(filename)
            data.to_csv(output_path, index=False)
            print(f"    💾 中間データ保存: {output_path}")
            return True
        except Exception as e:
            print(f"    ❌ データ保存エラー: {e}")
            return False
    
    def load_intermediate_data(self, filename: str) -> Optional[pd.DataFrame]:
        """中間データ読み込み"""
        
        try:
            input_path = self.config.get_feature_path(filename)
            if os.path.exists(input_path):
                data = pd.read_csv(input_path)
                print(f"    📂 中間データ読み込み: {input_path}")
                return data
            else:
                print(f"    ⚠️ 中間データが見つかりません: {input_path}")
                return None
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return None
