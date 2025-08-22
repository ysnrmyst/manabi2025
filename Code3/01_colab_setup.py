#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Google Colaboratory用 Code3 セットアップ
"""

import os
import sys
from google.colab import drive

def setup_colab_environment():
    """Google Colaboratory環境のセットアップ"""
    
    print("🚀 Google Colaboratory環境セットアップ開始...")
    
    # 1. Google Driveマウント
    print("\n📁 Google Driveマウント...")
    drive.mount('/content/drive')
    
    # 2. 必要なディレクトリ作成
    print("\n📂 ディレクトリ作成...")
    directories = [
        '/content/Code3',
        '/content/Code3/utils',
        '/content/Code3/outputs',
        '/content/Code3/models',
        '/content/Code3/features'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"    ✅ {directory}")
    
    # 3. 設定ファイル作成
    print("\n⚙️ 設定ファイル作成...")
    create_config_file()
    
    # 4. ユーティリティファイル作成
    print("\n🔧 ユーティリティファイル作成...")
    create_utility_files()
    
    print("\n✅ Google Colaboratory環境セットアップ完了！")

def create_config_file():
    """設定ファイル作成"""
    
    config_content = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Code3 設定ファイル - Google Colaboratory版
"""

import os

class Config:
    """Code3設定クラス - Google Colaboratory版"""
    
    # ==================== データ設定 ====================
    BASE_PATH = "/content/drive/MyDrive/MDXQ"  # Google Colab用
    
    # データファイル名
    TRAIN_FILE = "train.csv"
    TEST_FILE = "test.csv"
    
    # ==================== 特徴量設定 ====================
    LIGHT_FEATURES = True          # 軽量化特徴量使用
    MAX_FEATURES = 30              # 最大特徴量数
    FEATURE_SELECTION = True       # 特徴量選択実行
    
    # 特徴量カテゴリ
    BASIC_FEATURES = True          # 基本特徴量
    MARKET_FEATURES = True         # 市場環境特徴量
    SEGMENT_FEATURES = True        # 顧客セグメント特徴量
    MOMENTUM_FEATURES = True       # 勢いベース特徴量
    
    # ==================== モデル設定 ====================
    # モデルA（カバレッジモデル）
    MODEL_A_TRIALS = 50            # Optuna試行回数
    MODEL_A_OBJECTIVE = "auc"      # 最適化目的
    
    # モデルB（高確信度ハンター）
    MODEL_B_TRIALS = 50            # Optuna試行回数
    MODEL_B_THRESHOLD = 0.8        # 高確信度閾値
    MODEL_B_OBJECTIVE = "high_confidence"  # 最適化目的
    
    # ==================== 前処理設定 ====================
    # SMOTE設定
    SMOTE_TARGET_RATIO = 0.30      # 目標比率
    SMOTE_K_NEIGHBORS = 3          # k近傍数（軽量化）
    
    # スケーリング設定
    SCALER_TYPE = "RobustScaler"   # スケーラー種類
    SCALER_QUANTILE_RANGE = (15, 85)  # 分位点範囲
    
    # ==================== 評価設定 ====================
    VALIDATION_SIZE = 0.2          # 検証データ比率
    RANDOM_STATE = 42              # 乱数シード
    CV_FOLDS = 5                   # クロスバリデーション分割数
    
    # ==================== 実行設定 ====================
    SAVE_INTERMEDIATE = True       # 中間結果保存
    VERBOSE = True                 # 詳細出力
    PARALLEL = False               # 並列実行（メモリ節約）
    
    # 出力設定
    OUTPUT_DIR = "/content/Code3/outputs"
    MODEL_DIR = "/content/Code3/models"
    FEATURE_DIR = "/content/Code3/features"
    
    # ==================== 軽量化設定 ====================
    # メモリ効率化
    CHUNK_SIZE = 10000             # チャンクサイズ
    MEMORY_LIMIT = 0.8             # メモリ使用率制限
    
    # 計算効率化
    EARLY_STOPPING = True          # 早期停止
    MAX_ITERATIONS = 1000          # 最大反復回数
    
    # ==================== エラー処理設定 ====================
    MAX_RETRIES = 3                # 最大リトライ回数
    TIMEOUT_SECONDS = 300          # タイムアウト秒数
    GRACEFUL_DEGRADATION = True    # 段階的機能低下
    
    @classmethod
    def create_directories(cls):
        """必要なディレクトリを作成"""
        directories = [
            cls.OUTPUT_DIR,
            cls.MODEL_DIR,
            cls.FEATURE_DIR
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            print(f"📁 ディレクトリ作成: {directory}")
    
    @classmethod
    def get_data_path(cls, filename):
        """データファイルの完全パスを取得"""
        return os.path.join(cls.BASE_PATH, filename)
    
    @classmethod
    def get_output_path(cls, filename):
        """出力ファイルの完全パスを取得"""
        return os.path.join(cls.OUTPUT_DIR, filename)
    
    @classmethod
    def get_model_path(cls, filename):
        """モデルファイルの完全パスを取得"""
        return os.path.join(cls.MODEL_DIR, filename)
    
    @classmethod
    def get_feature_path(cls, filename):
        """特徴量ファイルの完全パスを取得"""
        return os.path.join(cls.FEATURE_DIR, filename)

# 設定インスタンス
config = Config()
'''
    
    with open('/content/Code3/config.py', 'w', encoding='utf-8') as f:
        f.write(config_content)
    
    print("    ✅ /content/Code3/config.py")

def create_utility_files():
    """ユーティリティファイル作成"""
    
    # data_utils.py
    data_utils_content = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
データ処理ユーティリティ - Google Colaboratory版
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
        
        print("\\n📂 データ読み込み開始...")
        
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

# 設定ファイル読み込み
sys.path.append('/content/Code3')
from config import config
'''
    
    with open('/content/Code3/utils/data_utils.py', 'w', encoding='utf-8') as f:
        f.write(data_utils_content)
    
    print("    ✅ /content/Code3/utils/data_utils.py")

if __name__ == "__main__":
    setup_colab_environment()
