# -*- coding: utf-8 -*-
"""
Code5 プロジェクト設定ファイル
生の履歴データを活用した購入・売却分離予測モデル
"""

import os
from datetime import datetime

class Config:
    """設定クラス"""
    
    # =============================================================================
    # パス設定
    # =============================================================================
    
    # Google Drive パス
    BASE_PATH = '/content/drive/MyDrive/MDXQ/Code5'
    DATA_PATH = f'{BASE_PATH}/data'
    OUTPUT_PATH = f'{BASE_PATH}/Result'
    
    # データファイルパス
    TRAIN_CSV = f'{DATA_PATH}/train.csv'
    TEST_CSV = f'{DATA_PATH}/test.csv'
    NIKKEI_CSV = f'{DATA_PATH}/Nikkei.csv'
    PRODUCT_LIST_CSV = f'{DATA_PATH}/商品リスト.csv'
    SUITABILITY_CSV = f'{DATA_PATH}/適合性判定シート一覧表.csv'
    TRANSACTION_CSV = f'{DATA_PATH}/約定データ一覧表.csv'
    HOLDING_DETAIL_CSV = f'{DATA_PATH}/月次保有明細.csv'
    
    # =============================================================================
    # 実験設定
    # =============================================================================
    
    EXPERIMENT_NAME = 'Code5_RawData_PurchaseSale_Separation'
    
    # 期間設定
    PERIODS = ['period_1', 'period_2', 'period_3', 'period_4', 'period_5', 'period_6']
    
    # =============================================================================
    # モデル設定
    # =============================================================================
    
    # 購入予測モデル
    PURCHASE_MODEL_A_PATH = f'{OUTPUT_PATH}/V01/05_purchase_model_a_optimized.pkl'
    PURCHASE_MODEL_B_PATH = f'{OUTPUT_PATH}/V01/05_purchase_model_b_optimized.pkl'
    PURCHASE_HYBRID_STRATEGY_PATH = f'{OUTPUT_PATH}/V01/05_purchase_hybrid_strategy.pkl'
    
    # 売却予測モデル
    SALE_MODEL_A_PATH = f'{OUTPUT_PATH}/V01/05_sale_model_a_optimized.pkl'
    SALE_MODEL_B_PATH = f'{OUTPUT_PATH}/V01/05_sale_model_b_optimized.pkl'
    SALE_HYBRID_STRATEGY_PATH = f'{OUTPUT_PATH}/V01/05_sale_hybrid_strategy.pkl'
    
    # 統合データ
    INTEGRATED_DATA_PATH = f'{OUTPUT_PATH}/V01/05_integrated_raw_data.pkl'
    
    # =============================================================================
    # 特徴量設定
    # =============================================================================
    
    # 除外カラム
    EXCLUDE_COLUMNS = [
        'ID', '顧客ID', '期間',
        '翌月_購入', '翌々月_購入', '翌々月_売却'  # 目的変数
    ]
    
    # 日付カラム
    DATE_COLUMNS = [
        '取引日', '基準年月',
        '取引_取引日_min', '取引_取引日_max'
    ]
    
    # 購入予測用特徴量
    PURCHASE_FEATURES = [
        # 時系列特徴量
        '過去3ヶ月_購入回数', '過去6ヶ月_購入回数',
        '前回購入からの経過日数', '購入頻度_変化率',
        
        # 商品関連特徴量
        '保有商品数', '商品カテゴリ_多様性',
        'リスクカテゴリ_分布', '新商品_反応性',
        
        # 市場環境特徴量
        '日経平均_相関', '市場変動_反応',
        '利益状況', '損失状況',
        
        # 顧客行動特徴量
        '購入傾向', '取引タイミング',
        '資金流入パターン', '新規資金_可能性'
    ]
    
    # 売却予測用特徴量
    SALE_FEATURES = [
        # 時系列特徴量
        '過去3ヶ月_売却回数', '過去6ヶ月_売却回数',
        '前回売却からの経過日数', '売却頻度_変化率',
        
        # 保有状況特徴量
        '保有期間_平均', '保有期間_最長',
        '含み益_状況', '含み損_状況',
        
        # 市場環境特徴量
        '市場急落_反応', '利益確定_傾向',
        '損失回避_傾向', '現金化_必要性',
        
        # 顧客行動特徴量
        '売却傾向', 'リスク管理_レベル',
        '利益確定_タイミング', '損失回避_タイミング'
    ]
    
    # =============================================================================
    # モデルパラメータ
    # =============================================================================
    
    # LightGBM基本パラメータ
    LIGHTGBM_BASE_PARAMS = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'random_state': 42
    }
    
    # Optuna最適化設定
    OPTUNA_SETTINGS = {
        'n_trials': 100,
        'timeout': 3600,  # 1時間
        'n_jobs': -1
    }
    
    # ハイブリッド戦略設定
    HYBRID_STRATEGY = {
        'model_a_priority_threshold': 0.5,  # 購入・売却共通
        'model_b_priority_threshold': 0.7,  # 購入・売却共通
        'coverage_ratio': 0.8  # カバレッジ率
    }
    
    # =============================================================================
    # 評価設定
    # =============================================================================
    
    # 評価指標
    EVALUATION_METRICS = ['auc', 'precision', 'recall', 'f1']
    
    # 閾値設定
    THRESHOLDS = [0.1, 0.3, 0.5, 0.7, 0.8]
    
    # サンプリング設定
    SAMPLE_SIZE_PER_PERIOD = 1000
    
    # =============================================================================
    # 出力設定
    # =============================================================================
    
    # ファイル名設定
    OUTPUT_FILES = {
        'purchase_predictions': 'test_purchase_predictions.csv',
        'sale_predictions': 'test_sale_predictions.csv',
        'purchase_priority_list': 'purchase_priority_list.csv',
        'sale_priority_list': 'sale_priority_list.csv',
        'integrated_data': 'integrated_raw_data.pkl',
        'purchase_features': 'purchase_features.pkl',
        'sale_features': 'sale_features.pkl'
    }
    
    # =============================================================================
    # ログ設定
    # =============================================================================
    
    LOG_LEVEL = 'INFO'
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # =============================================================================
    # 時間設定
    # =============================================================================
    
    # 日本時間設定
    TIMEZONE = 'Asia/Tokyo'
    
    @classmethod
    def get_experiment_path(cls, version='V01'):
        """実験ディレクトリのパスを取得"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        return f'{cls.OUTPUT_PATH}/{version}_{timestamp}'
    
    @classmethod
    def create_directories(cls):
        """必要なディレクトリを作成"""
        directories = [
            cls.BASE_PATH,
            cls.DATA_PATH,
            cls.OUTPUT_PATH
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            print(f"✅ ディレクトリ作成: {directory}")
    
    @classmethod
    def validate_data_files(cls):
        """データファイルの存在確認"""
        required_files = [
            cls.TRAIN_CSV,
            cls.TEST_CSV,
            cls.NIKKEI_CSV,
            cls.PRODUCT_LIST_CSV,
            cls.SUITABILITY_CSV,
            cls.TRANSACTION_CSV,
            cls.HOLDING_DETAIL_CSV
        ]
        
        missing_files = []
        for file_path in required_files:
            if not os.path.exists(file_path):
                missing_files.append(file_path)
        
        if missing_files:
            print("❌ 以下のデータファイルが見つかりません:")
            for file_path in missing_files:
                print(f"  - {file_path}")
            return False
        
        print("✅ 全データファイルが存在します")
        return True
