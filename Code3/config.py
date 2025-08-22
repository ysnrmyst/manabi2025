#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Code3 設定ファイル
Code2のノウハウを活かした最適化された設定
"""

import os

class Config:
    """Code3設定クラス"""
    
    # ==================== データ設定 ====================
    BASE_PATH = "/content/drive/MyDrive/MDXQ"  # Google Colab用
    # BASE_PATH = "."  # ローカル環境用
    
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
    OUTPUT_DIR = "Code3/outputs"
    MODEL_DIR = "Code3/models"
    FEATURE_DIR = "Code3/features"
    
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
