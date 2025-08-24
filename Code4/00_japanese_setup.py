# -*- coding: utf-8 -*-
"""
Code4 プロジェクト - Step 0: 初期設定
Google Colaboratory環境の初期化と設定クラスの定義
"""

import os
import sys
from datetime import datetime
import pytz

# =============================================================================
# 設定クラスの定義
# =============================================================================

class Config:
    """実験設定の集約クラス"""
    
    # ファイルパス
    TRAIN_PATH = '/content/drive/MyDrive/MDXQ/train.csv'
    TEST_PATH = '/content/drive/MyDrive/MDXQ/test.csv'
    NIKKEI_PATH = '/content/drive/MyDrive/MDXQ/Nikkei.csv'
    PRODUCT_LIST_PATH = '/content/drive/MyDrive/MDXQ/商品リスト.csv'
    SUITABILITY_PATH = '/content/drive/MyDrive/MDXQ/適合性判定シート一覧表.csv'
    TRANSACTION_PATH = '/content/drive/MyDrive/MDXQ/約定データ一覧表.csv'
    MONTHLY_HOLDINGS_DIR = '/content/drive/MyDrive/MDXQ/月次保有明細/'
    
    # 除外する未来情報のカラムリスト
    FUTURE_INFO_COLUMNS = [
        '翌月_売却',      # 未来の売却情報（データリーク）
        '翌月_購入',      # 未来の購入情報（データリーク）
        '翌々月_購入',    # 翌々月の購入情報（データリーク）
        '翌々月_売却',    # 翌々月の売却情報（データリーク）
        'ID',             # 識別子（データリーク）
        '顧客ID',         # 識別子
        # '基準年月',       # 時間情報（市場統合用に保持）
        '顧客氏名',       # 個人情報
        # 取引関連の識別子（データリーク）
        '取引コード',     # 取引識別子（データリーク）
        '商品名',         # 商品識別子（データリーク）
        '積立投資新規契約', # 取引結果情報（データリーク）
        # 予測時に利用できない情報
        '勧誘記録の具体性',     # 取引後の記録（データリーク）
        '内管の追加説明指示の有無', # 取引後の指示（データリーク）
        '上司の同席有無',       # 取引時の状況（データリーク）
        '親族の同席有無',       # 取引時の状況（データリーク）
        # 重複特徴量（取得価額_yを除外、取得価額_xを採用）
        '取得価額_y',     # 重複特徴量
    ]
    
    # 特徴量設定
    SELECTED_FEATURES = [
        '取得価額', '時価価額', '評価損益', '投資方針',
        '取得価額_log', '時価価額_log', '資産規模_大', '資産規模_小',
        '大資産_高収益', '小資産_高収益', '資産成長率', '資産成長_勢い',
        '総合_勢い_スコア', '中小規模_勢い', '高収益', '好収益',
        '取得価額_高額', '時価価額_高額', '市場アウトパフォーム', '損益率_vs_市場'
    ]
    
    # Optuna設定
    N_TRIALS = 100
    OPTUNA_TIMEOUT = 3600  # 1時間
    
    # 時間短縮設定（高速実行用）
    FAST_MODE = True  # 時間短縮モードの有効/無効
    FAST_N_TRIALS = 20  # 短縮時の試行回数
    FAST_CV_SPLITS = 3  # 短縮時のクロスバリデーション分割数
    FAST_EARLY_STOPPING_ROUNDS = 30  # 短縮時のearly stopping rounds
    
    # LightGBM設定
    LGBM_PARAMS = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'random_state': 42,
        'verbose': -1
    }
    
    # ハイパーパラメータ探索範囲
    PARAM_RANGES = {
        'learning_rate': (0.01, 0.3),
        'num_leaves': (20, 300),
        'max_depth': (3, 12),
        'reg_alpha': (0.0, 1.0),
        'reg_lambda': (0.0, 1.0),
        'subsample': (0.6, 1.0),
        'colsample_bytree': (0.6, 1.0),
        'min_child_weight': (1, 10),
        'min_child_samples': (10, 100)
    }
    
    # 日本時間設定
    TIMEZONE = 'Asia/Tokyo'
    
    # 出力パス
    OUTPUT_PATH = '/content/drive/MyDrive/MDXQ/temp/'
    REPORT_PATH = '/content/drive/MyDrive/MDXQ/reports/'
    
    # 実験フォルダ設定
    EXPERIMENT_BASE_PATH = '/content/drive/MyDrive/MDXQ/experiments/'
    EXPERIMENT_NAME = None  # 実行時に自動生成（日付_時間）
    
    # 高確信度閾値
    HIGH_CONFIDENCE_THRESHOLD = 0.8
    
    # 確率調整設定
    PROBABILITY_SCALE_FACTOR_MAX = 1.5
    PROBABILITY_CLIP_MAX = 0.95

# =============================================================================
# 実験フォルダ作成と設定クラス初期化
# =============================================================================

def initialize_experiment():
    """実験フォルダの作成と設定クラスの初期化"""
    from datetime import datetime
    import pytz
    import os
    
    # 既存の実験フォルダがあるかチェック
    existing_experiments = []
    if os.path.exists(Config.EXPERIMENT_BASE_PATH):
        for item in os.listdir(Config.EXPERIMENT_BASE_PATH):
            item_path = os.path.join(Config.EXPERIMENT_BASE_PATH, item)
            if os.path.isdir(item_path) and item.startswith('20'):  # 日付フォルダ
                existing_experiments.append(item)
    
    if existing_experiments:
        # 最新の実験フォルダを使用
        latest_experiment = sorted(existing_experiments)[-1]
        experiment_name = latest_experiment
        experiment_path = os.path.join(Config.EXPERIMENT_BASE_PATH, experiment_name)
        
        print(f"  🔄 既存の実験フォルダを使用: {experiment_name}")
        print(f"  📁 実験パス: {experiment_path}")
        
        # 設定クラスに実験パスを設定
        Config.EXPERIMENT_NAME = experiment_name
        Config.EXPERIMENT_PATH = experiment_path
        
        return experiment_path
    
    # 新しい実験フォルダを作成
    jst = pytz.timezone(Config.TIMEZONE)
    now = datetime.now(jst)
    experiment_name = now.strftime('%Y%m%d_%H%M%S')
    
    # 実験フォルダパスを設定
    experiment_path = os.path.join(Config.EXPERIMENT_BASE_PATH, experiment_name)
    
    # フォルダ作成
    os.makedirs(experiment_path, exist_ok=True)
    os.makedirs(os.path.join(experiment_path, 'config'), exist_ok=True)
    os.makedirs(os.path.join(experiment_path, 'reports'), exist_ok=True)
    os.makedirs(os.path.join(experiment_path, 'results'), exist_ok=True)
    
    print(f"  🆕 新しい実験フォルダを作成: {experiment_name}")
    print(f"  📁 実験パス: {experiment_path}")
    
    # 設定クラスに実験パスを設定
    Config.EXPERIMENT_NAME = experiment_name
    Config.EXPERIMENT_PATH = experiment_path
    
    return experiment_path

def save_config_backup():
    """設定クラスを実験フォルダに保存"""
    from datetime import datetime
    import pytz
    import os
    
    config_content = f"""
# Code4 実験設定
# 実験名: {Config.EXPERIMENT_NAME}
# 生成日時: {datetime.now(pytz.timezone(Config.TIMEZONE))}

class Config:
    # ファイルパス
    TRAIN_PATH = '{Config.TRAIN_PATH}'
    TEST_PATH = '{Config.TEST_PATH}'
    
    # 除外する未来情報のカラムリスト
    FUTURE_INFO_COLUMNS = {Config.FUTURE_INFO_COLUMNS}
    
    # 特徴量設定
    SELECTED_FEATURES = {Config.SELECTED_FEATURES}
    
    # Optuna設定
    N_TRIALS = {Config.N_TRIALS}
    OPTUNA_TIMEOUT = {Config.OPTUNA_TIMEOUT}
    
    # 実験フォルダ設定
    EXPERIMENT_NAME = '{Config.EXPERIMENT_NAME}'
    EXPERIMENT_PATH = '{Config.EXPERIMENT_PATH}'
    
    # その他の設定...
"""
    
    # 実験フォルダに設定を保存
    config_path = os.path.join(Config.EXPERIMENT_PATH, 'config', 'config.py')
    with open(config_path, 'w', encoding='utf-8') as f:
        f.write(config_content)
    
    # レポートも実験フォルダに保存
    report_path = os.path.join(Config.EXPERIMENT_PATH, 'reports', 'experiment_summary.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"""
# Code4 実験サマリー
# 実験名: {Config.EXPERIMENT_NAME}
# 開始日時: {datetime.now(pytz.timezone(Config.TIMEZONE))}

## 実験設定
- 特徴量数: {len(Config.SELECTED_FEATURES)}
- Optuna試行回数: {Config.N_TRIALS}
- 除外する未来情報: {len(Config.FUTURE_INFO_COLUMNS)}個

## 実行予定ステップ
1. Step 1: データ読み込み
2. Step 2: 特徴量エンジニアリング
3. Step 3: モデルA最適化
4. Step 4: モデルB最適化
5. Step 5: ハイブリッド統合
6. Step 6: 最終予測
7. Step 7: test.csv予測
""")

# =============================================================================
# メイン実行関数
# =============================================================================

def main():
    """メイン実行関数"""
    print("=" * 80)
    print("🚀 Code4 プロジェクト - Step 0: 初期設定")
    print("=" * 80)
    
    # 1. 必要なパッケージのインストール
    print("\n📦 必要なパッケージのインストール中...")
    try:
        import subprocess
        import sys
        
        # 必要なパッケージリスト
        packages = [
            'optuna',
            'lightgbm',
            'japanize-matplotlib',
            'pytz'
        ]
        
        for package in packages:
            try:
                __import__(package.replace('-', '_'))
                print(f"  ✅ {package}: 既にインストール済み")
            except ImportError:
                print(f"  📥 {package}: インストール中...")
                subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
                print(f"  ✅ {package}: インストール完了")
                
    except Exception as e:
        print(f"  ❌ パッケージインストールエラー: {e}")
        return False
    
    # 2. Google Driveのマウント
    print("\n🗂️ Google Driveのマウント中...")
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        print("  ✅ Google Driveマウント完了")
    except Exception as e:
        print(f"  ❌ Google Driveマウントエラー: {e}")
        return False
    
    # 3. 日本語表示設定
    print("\n🇯🇵 日本語表示設定中...")
    try:
        import matplotlib.pyplot as plt
        import japanize_matplotlib
        plt.rcParams['font.family'] = 'IPAexGothic'
        print("  ✅ 日本語表示設定完了")
    except Exception as e:
        print(f"  ⚠️ 日本語表示設定エラー: {e}")
    
    # 4. ディレクトリ構造の作成
    print("\n📁 ディレクトリ構造の作成中...")
    try:
        directories = [
            '/content/drive/MyDrive/MDXQ/temp/',
            '/content/drive/MyDrive/MDXQ/reports/',
            '/content/drive/MyDrive/MDXQ/experiments/',
            '/content/drive/MyDrive/MDXQ/config/',
            '/content/Code4/outputs/'
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            print(f"  ✅ {directory}: 作成完了")
            
    except Exception as e:
        print(f"  ❌ ディレクトリ作成エラー: {e}")
        return False
    
    # 5. 実験フォルダの初期化
    print("\n🔬 実験フォルダの初期化中...")
    try:
        experiment_path = initialize_experiment()
        print(f"  ✅ 実験フォルダ作成完了: {experiment_path}")
        
        # 設定クラスの保存
        save_config_backup()
        print(f"  ✅ 設定クラス保存完了: {Config.EXPERIMENT_PATH}/config/config.py")
        print(f"  ✅ 実験サマリー保存完了: {Config.EXPERIMENT_PATH}/reports/experiment_summary.txt")
        
    except Exception as e:
        print(f"  ❌ 実験フォルダ初期化エラー: {e}")
        return False
    
    # 6. 設定の確認
    print("\n📋 設定確認:")
    print(f"  📊 特徴量数: {len(Config.SELECTED_FEATURES)}")
    print(f"  🚫 除外する未来情報: {len(Config.FUTURE_INFO_COLUMNS)}個")
    print(f"  🔧 Optuna試行回数: {Config.N_TRIALS}")
    print(f"  🕐 タイムゾーン: {Config.TIMEZONE}")
    print(f"  📁 実験名: {Config.EXPERIMENT_NAME}")
    
    # 7. 完了メッセージ
    print("\n" + "=" * 80)
    print("✅ Step 0: 初期設定完了！")
    print("=" * 80)
    print("📋 次のステップ:")
    print("  1. Step 1: データ読み込み (01_step1_data_loader.py)")
    print("  2. Step 2: 特徴量エンジニアリング (02_step2_complete_feature_engineering.py)")
    print("  3. Step 3: モデルA最適化 (03_step3_model_a_optimization.py)")
    print("  4. Step 4: モデルB最適化 (04_step4_model_b_optimization.py)")
    print("  5. Step 5: ハイブリッド統合 (05_step5_hybrid_integration.py)")
    print("  6. Step 6: 最終予測 (06_step6_final_prediction.py)")
    print("  7. Step 7: test.csv予測 (07_step7_test_prediction_complete.py)")
    print("\n🎯 実験フォルダ:", Config.EXPERIMENT_PATH)
    
    return True

if __name__ == "__main__":
    main()
