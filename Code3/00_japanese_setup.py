#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Google Colaboratory用 日本語設定セットアップ
Matplotlib日本語表示対応
"""

import os
import sys
import subprocess
from google.colab import drive

def setup_japanese_environment():
    """日本語環境セットアップ"""
    
    print("=================================================================================")
    print("🇯🇵 Google Colaboratory 日本語環境セットアップ")
    print("=================================================================================")
    
    # 1. 必要なパッケージインストール
    print("\n📦 必要なパッケージインストール...")
    install_packages()
    
    # 2. Google Driveマウント
    print("\n📁 Google Driveマウント...")
    drive.mount('/content/drive')
    
    # 3. ディレクトリ作成
    print("\n📂 ディレクトリ作成...")
    create_directories()
    
    # 4. 日本語設定
    print("\n🇯🇵 日本語設定...")
    setup_japanese_display()
    
    print("\n✅ 日本語環境セットアップ完了！")

def install_packages():
    """必要なパッケージインストール"""
    
    packages = [
        'japanize-matplotlib',
        'lightgbm',
        'optuna',
        'imbalanced-learn',
        'scikit-learn',
        'pandas',
        'numpy'
    ]
    
    for package in packages:
        try:
            print(f"    📦 {package} インストール中...")
            subprocess.check_call([
                sys.executable, '-m', 'pip', 'install', package, '--quiet'
            ])
            print(f"    ✅ {package} インストール完了")
        except subprocess.CalledProcessError as e:
            print(f"    ⚠️ {package} インストールエラー: {e}")
            # 既にインストールされている場合はスキップ
            pass

def create_directories():
    """必要なディレクトリ作成"""
    
    directories = [
        '/content/Code3',
        '/content/Code3/utils',
        '/content/Code3/outputs',
        '/content/Code3/models',
        '/content/Code3/features',
        '/content/drive/MyDrive/MDXQ/temp'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"    ✅ ディレクトリ作成: {directory}")

def setup_japanese_display():
    """日本語表示設定"""
    
    # japanize_matplotlib設定
    try:
        import japanize_matplotlib
        print("    ✅ japanize_matplotlib 設定完了")
    except ImportError:
        print("    ❌ japanize_matplotlib インポートエラー")
        return False
    
    # matplotlib設定
    try:
        import matplotlib.pyplot as plt
        import matplotlib as mpl
        
        # 日本語フォント設定
        plt.rcParams['font.family'] = ['DejaVu Sans', 'Hiragino Sans', 'Yu Gothic', 'Meiryo', 'Takao', 'IPAexGothic', 'IPAPGothic', 'VL PGothic', 'Noto Sans CJK JP']
        
        # 文字化け対策
        plt.rcParams['axes.unicode_minus'] = False
        
        print("    ✅ matplotlib 日本語設定完了")
        
        # テスト表示
        test_japanese_display()
        
    except Exception as e:
        print(f"    ❌ matplotlib 設定エラー: {e}")
        return False
    
    return True

def test_japanese_display():
    """日本語表示テスト"""
    
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        
        # テストデータ作成
        x = np.linspace(0, 10, 100)
        y = np.sin(x)
        
        # 日本語テストグラフ作成
        plt.figure(figsize=(10, 6))
        plt.plot(x, y, label='正弦波')
        plt.title('日本語表示テスト - 正弦波グラフ')
        plt.xlabel('時間 (秒)')
        plt.ylabel('振幅')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 保存
        test_file = '/content/Code3/outputs/japanese_test.png'
        plt.savefig(test_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"    ✅ 日本語表示テスト完了: {test_file}")
        
    except Exception as e:
        print(f"    ⚠️ 日本語表示テストエラー: {e}")

def create_config_file():
    """設定ファイル作成"""
    
    config_content = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Code3 設定ファイル - Google Colaboratory版（日本語対応）
"""

import os
import matplotlib.pyplot as plt
import japanize_matplotlib

class Config:
    """Code3設定クラス - Google Colaboratory版（日本語対応）"""
    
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
    
    # ==================== 日本語表示設定 ====================
    JAPANESE_DISPLAY = True        # 日本語表示有効
    FONT_SIZE = 12                 # フォントサイズ
    FIGURE_SIZE = (12, 8)          # 図のサイズ
    
    @classmethod
    def setup_japanese_display(cls):
        """日本語表示設定"""
        if cls.JAPANESE_DISPLAY:
            # matplotlib日本語設定
            plt.rcParams['font.family'] = ['DejaVu Sans', 'Hiragino Sans', 'Yu Gothic', 'Meiryo', 'Takao', 'IPAexGothic', 'IPAPGothic', 'VL PGothic', 'Noto Sans CJK JP']
            plt.rcParams['axes.unicode_minus'] = False
            plt.rcParams['font.size'] = cls.FONT_SIZE
            plt.rcParams['figure.figsize'] = cls.FIGURE_SIZE
    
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

# 日本語表示設定適用
config.setup_japanese_display()
'''
    
    with open('/content/Code3/config.py', 'w', encoding='utf-8') as f:
        f.write(config_content)
    
    print("    ✅ 日本語対応設定ファイル作成: /content/Code3/config.py")

def main():
    """メイン実行関数"""
    
    # 日本語環境セットアップ
    setup_japanese_environment()
    
    # 設定ファイル作成
    create_config_file()
    
    print("\n=================================================================================")
    print("🎯 日本語環境セットアップ完了")
    print("=================================================================================")
    print("✅ 完了項目:")
    print("  📦 必要なパッケージインストール")
    print("  📁 Google Driveマウント")
    print("  📂 ディレクトリ作成")
    print("  🇯🇵 日本語表示設定")
    print("  ⚙️ 日本語対応設定ファイル作成")
    print("\n🎯 次のステップ:")
    print("  📂 Step 1: データ読み込み")
    print("  🔧 Step 2: 特徴量エンジニアリング")
    print("  🎯 Step 3: モデルA最適化")

if __name__ == "__main__":
    main()
