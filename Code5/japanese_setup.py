# -*- coding: utf-8 -*-
"""
Code5 プロジェクト - 日本語環境設定
Google Colaboratory環境での日本語表示・処理設定
"""

import sys
import os
import warnings
import pandas as pd
import numpy as np
from datetime import datetime
import pytz

# 警告の無効化
warnings.filterwarnings('ignore')

def initialize_japanese_environment():
    """日本語環境の初期化"""
    print("🔧 日本語環境の初期化中...")
    
    # 1. パンダスの日本語設定
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', 100)
    pd.set_option('display.width', 1000)
    pd.set_option('display.unicode.east_asian_width', True)
    
    # 2. 数値表示設定
    pd.set_option('display.float_format', '{:.4f}'.format)
    
    # 3. タイムゾーン設定
    jst = pytz.timezone('Asia/Tokyo')
    
    print("  ✅ パンダス設定完了")
    print("  ✅ 数値表示設定完了")
    print("  ✅ タイムゾーン設定完了")
    
    return jst

def setup_experiment_environment(experiment_name):
    """実験環境のセットアップ"""
    print(f"🔧 実験環境のセットアップ: {experiment_name}")
    
    # 1. 必要なライブラリのインポート
    try:
        import lightgbm as lgb
        import optuna
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
        from sklearn.preprocessing import LabelEncoder
        print("  ✅ 機械学習ライブラリ読み込み完了")
    except ImportError as e:
        print(f"  ❌ ライブラリ読み込みエラー: {e}")
        return False
    
    # 2. 実験ディレクトリの作成
    from config import Config
    Config.create_directories()
    
    # 3. データファイルの存在確認
    if not Config.validate_data_files():
        print("  ⚠️ データファイルが不足しています")
        print("  📋 必要なファイル:")
        print("    - train.csv")
        print("    - test.csv")
        print("    - Nikkei.csv")
        print("    - 商品リスト.csv")
        print("    - 適合性判定シート一覧表.csv")
        print("    - 約定データ一覧表.csv")
        print("    - 月次保有明細.csv")
    
    print("  ✅ 実験環境セットアップ完了")
    return True

def create_experiment_timestamp():
    """実験用タイムスタンプの作成"""
    jst = pytz.timezone('Asia/Tokyo')
    now = datetime.now(jst)
    return now.strftime('%Y%m%d_%H%M%S')

def format_japanese_datetime(dt):
    """日本語形式での日時フォーマット"""
    jst = pytz.timezone('Asia/Tokyo')
    if dt.tzinfo is None:
        dt = jst.localize(dt)
    return dt.strftime('%Y年%m月%d日 %H時%M分%S秒')

def print_experiment_header(experiment_name, step_name):
    """実験ヘッダーの表示"""
    print("=" * 80)
    print(f"🚀 {experiment_name} - {step_name}")
    print("=" * 80)
    print(f"📅 開始時刻: {format_japanese_datetime(datetime.now())}")
    print(f"🔧 環境: Google Colaboratory + Google Drive")
    print(f"🎯 目標: 生の履歴データからの購入・売却分離予測")

def print_experiment_footer(experiment_name, step_name, success=True):
    """実験フッターの表示"""
    print("\n" + "=" * 80)
    if success:
        print(f"✅ {experiment_name} - {step_name} 完了！")
    else:
        print(f"❌ {experiment_name} - {step_name} 失敗")
    print("=" * 80)
    print(f"📅 終了時刻: {format_japanese_datetime(datetime.now())}")

def print_data_summary(df, name):
    """データサマリーの表示"""
    print(f"\n📊 {name} データサマリー:")
    print(f"  📏 サイズ: {df.shape}")
    print(f"  📋 カラム数: {len(df.columns)}")
    print(f"  📊 メモリ使用量: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # データ型の分布
    dtype_counts = df.dtypes.value_counts()
    print(f"  🔧 データ型分布:")
    for dtype, count in dtype_counts.items():
        print(f"    - {dtype}: {count}個")
    
    # 欠損値の確認
    missing_counts = df.isnull().sum()
    if missing_counts.sum() > 0:
        print(f"  ⚠️ 欠損値:")
        for col, count in missing_counts[missing_counts > 0].items():
            print(f"    - {col}: {count}件 ({count/len(df)*100:.2f}%)")
    else:
        print(f"  ✅ 欠損値なし")

def print_model_performance(metrics, model_name):
    """モデル性能の表示"""
    print(f"\n📈 {model_name} 性能:")
    for metric_name, value in metrics.items():
        if isinstance(value, float):
            print(f"  📊 {metric_name}: {value:.4f}")
        else:
            print(f"  📊 {metric_name}: {value}")

def print_feature_importance(importance_df, top_n=10):
    """特徴量重要度の表示"""
    print(f"\n⭐ 特徴量重要度（上位{top_n}個）:")
    for i, (feature, importance) in enumerate(importance_df.head(top_n).iterrows(), 1):
        print(f"  {i:2d}. {feature}: {importance:.4f}")

def print_prediction_summary(predictions, true_labels=None):
    """予測結果サマリーの表示"""
    print(f"\n🎯 予測結果サマリー:")
    print(f"  📊 予測数: {len(predictions)}")
    print(f"  📈 平均確率: {predictions.mean():.4f}")
    print(f"  📊 確率範囲: {predictions.min():.4f} - {predictions.max():.4f}")
    print(f"  📊 確率標準偏差: {predictions.std():.4f}")
    
    # 閾値別の予測件数
    thresholds = [0.1, 0.3, 0.5, 0.7, 0.8]
    print(f"  📋 閾値別予測件数:")
    for threshold in thresholds:
        count = (predictions >= threshold).sum()
        ratio = count / len(predictions) * 100
        print(f"    - 確率 >= {threshold}: {count}件 ({ratio:.1f}%)")
    
    # 真のラベルがある場合の評価
    if true_labels is not None:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(true_labels, predictions)
        print(f"  📊 AUCスコア: {auc:.4f}")

def save_experiment_results(results, file_path, experiment_name):
    """実験結果の保存"""
    import pickle
    
    # 結果にメタデータを追加
    results['experiment_name'] = experiment_name
    results['timestamp'] = create_experiment_timestamp()
    results['environment'] = 'Google Colaboratory'
    
    # 保存
    with open(file_path, 'wb') as f:
        pickle.dump(results, f)
    
    print(f"  ✅ 実験結果保存完了: {file_path}")

def load_experiment_results(file_path):
    """実験結果の読み込み"""
    import pickle
    
    try:
        with open(file_path, 'rb') as f:
            results = pickle.load(f)
        print(f"  ✅ 実験結果読み込み完了: {file_path}")
        return results
    except Exception as e:
        print(f"  ❌ 実験結果読み込みエラー: {e}")
        return None

# グローバル設定
JST = initialize_japanese_environment()

# 便利な関数
def get_current_time():
    """現在時刻の取得（JST）"""
    return datetime.now(JST)

def format_percentage(value, total):
    """パーセンテージのフォーマット"""
    return f"{value/total*100:.1f}%"

def format_number(value):
    """数値のフォーマット"""
    if value >= 1000000:
        return f"{value/1000000:.1f}M"
    elif value >= 1000:
        return f"{value/1000:.1f}K"
    else:
        return f"{value:,}"
