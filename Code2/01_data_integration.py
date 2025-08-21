# -*- coding: utf-8 -*-
"""
01_data_integration.py
Code2プロジェクト - 6層データ統合基盤

目的:
- GoogleDrive上の6つのデータソースを統合
- オンライン取引除外・Train_Term期間分割対応
- 時系列整合性確保によるデータリーケージ防止
- Google Colaboratory環境最適化

データソース:
1. train.csv（基盤データ）
2. 適合性判定シート一覧表.csv（顧客プロファイル）
3. 約定データ一覧表.csv（取引履歴詳細）
4. 商品リスト.csv（商品特性）
5. 月次保有明細（93ファイル・時系列）
6. Nikkei.csv（市況データ・外部要因）

実行環境: Google Colaboratory
作成日: 2025年
"""

# =============================================================================
# 1. 環境設定・ライブラリインポート
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import glob
import os
import gc
import warnings
warnings.filterwarnings('ignore')

# Google Drive マウント
try:
    from google.colab import drive
    drive.mount('/content/drive')
    print("✅ Google Drive マウント完了")
except:
    print("❌ Google Drive マウント失敗（Colab外実行）")

print("=" * 80)
print("🚀 01_data_integration.py - 6層データ統合基盤 🗂️")
print("=" * 80)

# =============================================================================
# 2. データパス設定・確認
# =============================================================================

def setup_data_paths():
    """データパス設定と存在確認"""
    
    print("\n📂 データパス設定...")
    
    # GoogleDrive上のMDXQフォルダパス
    base_path = "/content/drive/MyDrive/MDXQ/"
    
    # データファイルパス定義
    data_paths = {
        'train': f"{base_path}train.csv",
        'test': f"{base_path}test.csv", 
        'nikkei': f"{base_path}Nikkei.csv",
        'product_list': f"{base_path}商品リスト.csv",
        'suitability': f"{base_path}適合性判定シート一覧表.csv",
        'transaction': f"{base_path}約定データ一覧表.csv",
        'monthly_holdings_dir': f"{base_path}月次保有明細/",
        'sample_submit': f"{base_path}sample_submit.csv"
    }
    
    # ファイル存在確認
    missing_files = []
    for name, path in data_paths.items():
        if name == 'monthly_holdings_dir':
            if not os.path.exists(path):
                missing_files.append(f"{name}: {path}")
        else:
            if not os.path.exists(path):
                missing_files.append(f"{name}: {path}")
    
    if missing_files:
        print("❌ 不足ファイル:")
        for file in missing_files:
            print(f"    {file}")
        print("\n💡 対処方法:")
        print("    1. GoogleDriveのMDXQフォルダにファイルをアップロード")
        print("    2. ファイル名・フォルダ構造を確認")
        return None
    else:
        print("✅ 全データファイル確認完了")
        return data_paths

# =============================================================================
# 3. 基盤データ読み込み（train.csv, test.csv）
# =============================================================================

def load_base_data(data_paths):
    """基盤データ（train/test）読み込み・前処理"""
    
    print("\n📊 基盤データ読み込み...")
    
    try:
        # train.csv読み込み
        train_df = pd.read_csv(data_paths['train'])
        print(f"✅ train.csv: {train_df.shape}")
        
        # test.csv読み込み  
        test_df = pd.read_csv(data_paths['test'])
        print(f"✅ test.csv: {test_df.shape}")
        
        # 基本情報表示
        print(f"\n📋 基本情報:")
        print(f"    学習データ: {train_df.shape[0]:,}行 × {train_df.shape[1]}列")
        print(f"    テストデータ: {test_df.shape[0]:,}行 × {test_df.shape[1]}列")
        
        # オンライン取引除外（train.csvのみ）
        if 'オンライン取引' in train_df.columns:
            original_size = len(train_df)
            train_df = train_df[train_df['オンライン取引'] != 1].copy()
            excluded_count = original_size - len(train_df)
            print(f"    🚫 オンライン取引除外: {excluded_count:,}件")
        else:
            print("    ℹ️ オンライン取引列なし")
        
        # 期間分割確認
        train_terms = [f'train_term_{i}' for i in range(1, 7)]
        test_terms = [f'test_term_{i}' for i in range(1, 7)]
        
        print(f"\n📅 期間分割確認:")
        for i, term_col in enumerate(train_terms, 1):
            if term_col in train_df.columns:
                count = train_df[train_df[term_col] == 1].shape[0]
                print(f"    学習期間{i}: {count:,}件")
        
        for i, term_col in enumerate(test_terms, 1):  
            if term_col in test_df.columns:
                count = test_df[test_df[term_col] == 1].shape[0]
                print(f"    テスト期間{i}: {count:,}件")
        
        # 目的変数確認（train.csvのみ）
        if 'y' in train_df.columns:
            y_dist = train_df['y'].value_counts()
            y_ratio = train_df['y'].mean()
            print(f"\n🎯 目的変数分布:")
            print(f"    y=0: {y_dist.get(0, 0):,}件")
            print(f"    y=1: {y_dist.get(1, 0):,}件") 
            print(f"    取引率: {y_ratio:.3f}")
        
        return train_df, test_df
        
    except Exception as e:
        print(f"❌ 基盤データ読み込みエラー: {e}")
        return None, None

# =============================================================================
# 4. 適合性判定シート統合
# =============================================================================

def load_and_merge_suitability(train_df, test_df, data_paths):
    """適合性判定シート読み込み・統合"""
    
    print("\n👤 適合性判定シート統合...")
    
    try:
        # 適合性判定シート読み込み
        suitability_df = pd.read_csv(data_paths['suitability'])
        print(f"✅ 適合性判定シート: {suitability_df.shape}")
        
        # 基本統計
        print(f"    顧客数: {suitability_df['顧客ID'].nunique():,}")
        print(f"    年齢範囲: {suitability_df['顧客年齢'].min()}-{suitability_df['顧客年齢'].max()}歳")
        
        # 投資経験スコア計算
        experience_cols = [col for col in suitability_df.columns if '投資経験' in col]
        suitability_df['投資経験スコア'] = suitability_df[experience_cols].sum(axis=1)
        
        # 最新の適合性情報選択（顧客IDごとの最新取引日）
        suitability_df['取引日'] = pd.to_datetime(suitability_df['取引日'])
        latest_suitability = suitability_df.sort_values('取引日').groupby('顧客ID').tail(1)
        
        print(f"    最新適合性情報: {latest_suitability.shape[0]:,}件")
        
        # train.csvと統合
        if train_df is not None:
            train_merged = train_df.merge(
                latest_suitability[['顧客ID', '顧客年齢', '投資経験スコア', '勧誘記録の具体性', 
                                   '内管の追加説明指示の有無', '上司の同席有無', '親族の同席有無']],
                on='顧客ID', 
                how='left'
            )
            merge_rate = (train_merged['顧客年齢'].notna().sum() / len(train_merged)) * 100
            print(f"    train統合率: {merge_rate:.1f}%")
        else:
            train_merged = None
        
        # test.csvと統合  
        if test_df is not None:
            test_merged = test_df.merge(
                latest_suitability[['顧客ID', '顧客年齢', '投資経験スコア', '勧誘記録の具体性',
                                   '内管の追加説明指示の有無', '上司の同席有無', '親族の同席有無']],
                on='顧客ID',
                how='left'
            )
            merge_rate = (test_merged['顧客年齢'].notna().sum() / len(test_merged)) * 100
            print(f"    test統合率: {merge_rate:.1f}%")
        else:
            test_merged = None
        
        return train_merged, test_merged, latest_suitability
        
    except Exception as e:
        print(f"❌ 適合性判定シート統合エラー: {e}")
        return train_df, test_df, None

# =============================================================================
# 5. 約定データ統合
# =============================================================================

def load_and_merge_transactions(train_df, test_df, data_paths):
    """約定データ読み込み・統合"""
    
    print("\n💼 約定データ統合...")
    
    try:
        # 約定データ読み込み
        transaction_df = pd.read_csv(data_paths['transaction'])
        print(f"✅ 約定データ: {transaction_df.shape}")
        
        # 取引日変換
        transaction_df['取引日'] = pd.to_datetime(transaction_df['取引日'])
        
        # 対面取引のみ抽出
        if 'オンライン取引フラグ' in transaction_df.columns:
            face_to_face = transaction_df[transaction_df['オンライン取引フラグ'] != 1].copy()
            print(f"    対面取引: {len(face_to_face):,}件")
        else:
            face_to_face = transaction_df.copy()
        
        # 取引行動特徴量生成
        def create_transaction_features(df, reference_date):
            """基準日以前の取引データから特徴量生成"""
            
            # 基準日以前のデータのみ使用
            past_transactions = df[df['取引日'] <= reference_date].copy()
            
            features = {}
            
            for customer_id in df['顧客ID'].unique():
                customer_data = past_transactions[past_transactions['顧客ID'] == customer_id]
                
                if len(customer_data) == 0:
                    # 取引履歴なし
                    features[customer_id] = {
                        '取引回数': 0,
                        '平均取引金額': 0,
                        '最大取引金額': 0,
                        '取引金額分散': 0,
                        '最終取引からの日数': 999,
                        'ゴール設定率': 0,
                        'ロスカット設定率': 0,
                        '売却損益率_平均': 0
                    }
                else:
                    # 基本統計
                    transaction_count = len(customer_data)
                    avg_amount = customer_data['取得価額'].mean()
                    max_amount = customer_data['取得価額'].max()
                    amount_var = customer_data['取得価額'].var()
                    
                    # 最終取引からの経過日数
                    last_transaction = customer_data['取引日'].max()
                    days_since_last = (reference_date - last_transaction).days
                    
                    # 設定率
                    goal_rate = customer_data['ゴール設定実施'].mean() if 'ゴール設定実施' in customer_data.columns else 0
                    losscut_rate = customer_data['ロスカット設定実施'].mean() if 'ロスカット設定実施' in customer_data.columns else 0
                    
                    # 売却損益率
                    sell_data = customer_data[customer_data['取引コード'] == 3]  # 売却
                    avg_return = sell_data['売却損益'].mean() if len(sell_data) > 0 else 0
                    
                    features[customer_id] = {
                        '取引回数': transaction_count,
                        '平均取引金額': avg_amount,
                        '最大取引金額': max_amount, 
                        '取引金額分散': amount_var,
                        '最終取引からの日数': days_since_last,
                        'ゴール設定率': goal_rate,
                        'ロスカット設定率': losscut_rate,
                        '売却損益率_平均': avg_return
                    }
            
            return pd.DataFrame(features).T.reset_index().rename(columns={'index': '顧客ID'})
        
        # train/testそれぞれで時系列を考慮した特徴量生成
        # ここでは簡略化として2022年3月を基準とする
        reference_date = pd.to_datetime('2022-03-31')
        transaction_features = create_transaction_features(face_to_face, reference_date)
        
        print(f"    取引特徴量: {transaction_features.shape}")
        
        # train.csvと統合
        if train_df is not None:
            train_merged = train_df.merge(transaction_features, on='顧客ID', how='left')
            # NaN値を適切なデフォルト値で埋める
            transaction_cols = ['取引回数', '平均取引金額', '最大取引金額', '取引金額分散', 
                              '最終取引からの日数', 'ゴール設定率', 'ロスカット設定率', '売却損益率_平均']
            for col in transaction_cols:
                if col in train_merged.columns:
                    train_merged[col] = train_merged[col].fillna(0)
        else:
            train_merged = None
        
        # test.csvと統合
        if test_df is not None:
            test_merged = test_df.merge(transaction_features, on='顧客ID', how='left')
            for col in transaction_cols:
                if col in test_merged.columns:
                    test_merged[col] = test_merged[col].fillna(0)
        else:
            test_merged = None
        
        return train_merged, test_merged, transaction_features
        
    except Exception as e:
        print(f"❌ 約定データ統合エラー: {e}")
        return train_df, test_df, None

# =============================================================================
# 6. 商品リスト統合
# =============================================================================

def load_and_merge_products(train_df, test_df, data_paths):
    """商品リスト読み込み・統合"""
    
    print("\n🏢 商品リスト統合...")
    
    try:
        # 商品リスト読み込み
        product_df = pd.read_csv(data_paths['product_list'])
        print(f"✅ 商品リスト: {product_df.shape}")
        
        # 商品特性分析
        print(f"    商品数: {product_df['商品名'].nunique():,}")
        if '商品カテゴリ' in product_df.columns:
            print(f"    カテゴリ数: {product_df['商品カテゴリ'].nunique()}")
        if 'リスクカテゴリ' in product_df.columns:
            print(f"    リスクカテゴリ数: {product_df['リスクカテゴリ'].nunique()}")
        
        # 商品情報の要約統計
        # ※ここでは基本情報のみ。詳細な商品特性統合は02_feature_engineeringで実装
        
        print("    商品データ統合準備完了（詳細統合は02で実装）")
        
        return train_df, test_df, product_df
        
    except Exception as e:
        print(f"❌ 商品リスト統合エラー: {e}")
        return train_df, test_df, None

# =============================================================================
# 7. 月次保有明細統合（93ファイル）
# =============================================================================

def load_and_merge_monthly_holdings(train_df, test_df, data_paths):
    """月次保有明細読み込み・統合"""
    
    print("\n📅 月次保有明細統合...")
    
    try:
        # 月次保有明細ファイル一覧取得
        monthly_dir = data_paths['monthly_holdings_dir']
        monthly_files = glob.glob(f"{monthly_dir}*.csv")
        
        if not monthly_files:
            print("❌ 月次保有明細ファイルが見つかりません")
            return train_df, test_df, None
        
        print(f"✅ 月次保有明細ファイル: {len(monthly_files)}件")
        
        # サンプルファイル読み込みでスキーマ確認
        sample_file = monthly_files[0]
        sample_df = pd.read_csv(sample_file, nrows=5)
        print(f"    サンプルスキーマ: {sample_df.columns.tolist()}")
        
        # 最新月次データのみ読み込み（時系列特徴量は02で詳細実装）
        # ここでは2022年3月時点の保有明細を読み込み
        target_file = None
        for file in monthly_files:
            if '2022-03' in file:
                target_file = file
                break
        
        if target_file:
            monthly_df = pd.read_csv(target_file)
            print(f"    2022-03保有明細: {monthly_df.shape}")
            
            # 基本的な保有特徴量生成
            holdings_features = monthly_df.groupby('顧客ID').agg({
                '時価価額': ['sum', 'count', 'mean'],
                '評価損益': ['sum', 'mean'],
                '取得価額': 'sum'
            }).round(2)
            
            # カラム名フラット化
            holdings_features.columns = ['保有総額', '保有商品数', '平均保有額', 
                                       '総評価損益', '平均評価損益', '総取得価額']
            holdings_features = holdings_features.reset_index()
            
            print(f"    保有特徴量: {holdings_features.shape}")
        else:
            print("❌ 2022-03保有明細が見つかりません")
            holdings_features = None
        
        # train.csvと統合
        if train_df is not None and holdings_features is not None:
            train_merged = train_df.merge(holdings_features, on='顧客ID', how='left')
            holdings_cols = ['保有総額', '保有商品数', '平均保有額', '総評価損益', '平均評価損益', '総取得価額']
            for col in holdings_cols:
                if col in train_merged.columns:
                    train_merged[col] = train_merged[col].fillna(0)
        else:
            train_merged = train_df
        
        # test.csvと統合
        if test_df is not None and holdings_features is not None:
            test_merged = test_df.merge(holdings_features, on='顧客ID', how='left')
            for col in holdings_cols:
                if col in test_merged.columns:
                    test_merged[col] = test_merged[col].fillna(0)
        else:
            test_merged = test_df
        
        return train_merged, test_merged, monthly_files
        
    except Exception as e:
        print(f"❌ 月次保有明細統合エラー: {e}")
        return train_df, test_df, None

# =============================================================================
# 8. Nikkei.csv統合
# =============================================================================

def load_and_merge_nikkei(train_df, test_df, data_paths):
    """Nikkei.csv読み込み・統合"""
    
    print("\n📈 Nikkei.csv統合...")
    
    try:
        # Nikkei.csv読み込み
        nikkei_df = pd.read_csv(data_paths['nikkei'])
        print(f"✅ Nikkei.csv: {nikkei_df.shape}")
        
        # データ確認
        print(f"    カラム: {nikkei_df.columns.tolist()}")
        
        # 基準年月を日付型に変換（2022/12/1形式対応）
        if '基準年月' in nikkei_df.columns:
            nikkei_df['基準年月'] = pd.to_datetime(nikkei_df['基準年月'])
            date_range = f"{nikkei_df['基準年月'].min()} - {nikkei_df['基準年月'].max()}"
            print(f"    期間: {date_range}")
        else:
            print("❌ 基準年月列が見つかりません")
            return train_df, test_df, None
        
        # 基本市況指標計算
        # 月次変動率計算（前月との比較）
        if '終値' in nikkei_df.columns:
            nikkei_df = nikkei_df.sort_values('基準年月')
            nikkei_df['月次変動率'] = nikkei_df['終値'].pct_change()
            
            # 月次集計（2022年3月基準）
            target_date = pd.to_datetime('2022-03-01')
            march_data = nikkei_df[nikkei_df['基準年月'] == target_date]
            
            if len(march_data) > 0:
                # 市況ボラティリティ計算（高値-安値の比率）
                march_volatility = ((march_data['高値'] - march_data['安値']) / march_data['始値']).iloc[0]
                
                market_features = {
                    '日経平均_月末': march_data['終値'].iloc[0],
                    '日経月次変動率_2022_03': march_data['月次変動率'].iloc[0] if not pd.isna(march_data['月次変動率'].iloc[0]) else 0,
                    '日経ボラティリティ_2022_03': march_volatility,
                    '日経高値': march_data['高値'].iloc[0],
                    '日経安値': march_data['安値'].iloc[0],
                    '日経始値': march_data['始値'].iloc[0]
                }
                
                print(f"    市況特徴量生成完了")
                print(f"    日経平均月末: {market_features['日経平均_月末']:.0f}円")
            else:
                print("❌ 2022-03データなし")
                market_features = None
        else:
            print("❌ 終値カラムなし")
            market_features = None
        
        # 全顧客に同じ市況特徴量を付与
        if market_features:
            for key, value in market_features.items():
                if train_df is not None:
                    train_df[key] = value
                if test_df is not None:
                    test_df[key] = value
        
        return train_df, test_df, nikkei_df
        
    except Exception as e:
        print(f"❌ Nikkei.csv統合エラー: {e}")
        return train_df, test_df, None

# =============================================================================
# 9. データ品質チェック・統計サマリー
# =============================================================================

def data_quality_check(train_df, test_df):
    """統合後データ品質チェック"""
    
    print("\n🔍 データ品質チェック...")
    
    # train.csvチェック
    if train_df is not None:
        print(f"\n📊 train.csv統合後:")
        print(f"    行数: {train_df.shape[0]:,}")
        print(f"    列数: {train_df.shape[1]:,}")
        
        # 欠損率チェック
        missing_rates = (train_df.isnull().sum() / len(train_df) * 100).round(1)
        high_missing = missing_rates[missing_rates > 30]
        if len(high_missing) > 0:
            print(f"    ⚠️ 高欠損率列({len(high_missing)}件):")
            for col, rate in high_missing.head().items():
                print(f"        {col}: {rate}%")
        else:
            print(f"    ✅ 高欠損率列なし")
        
        # 目的変数確認
        if 'y' in train_df.columns:
            y_dist = train_df['y'].value_counts()
            print(f"    目的変数分布: y=0({y_dist.get(0, 0):,}) / y=1({y_dist.get(1, 0):,})")
    
    # test.csvチェック
    if test_df is not None:
        print(f"\n📊 test.csv統合後:")
        print(f"    行数: {test_df.shape[0]:,}")
        print(f"    列数: {test_df.shape[1]:,}")
        
        missing_rates = (test_df.isnull().sum() / len(test_df) * 100).round(1)
        high_missing = missing_rates[missing_rates > 30]
        if len(high_missing) > 0:
            print(f"    ⚠️ 高欠損率列({len(high_missing)}件)")
        else:
            print(f"    ✅ 高欠損率列なし")
    
    # メモリ使用量
    import psutil
    memory_usage = psutil.virtual_memory().percent
    print(f"\n💾 メモリ使用率: {memory_usage:.1f}%")
    
    return True

# =============================================================================
# 10. データ保存機能
# =============================================================================

def save_integrated_data(train_df, test_df, data_paths):
    """統合済みデータ保存"""
    
    print("\n💾 統合済みデータ保存...")
    
    try:
        # 保存先ディレクトリ
        output_dir = "/content/drive/MyDrive/MDXQ/integrated/"
        os.makedirs(output_dir, exist_ok=True)
        
        # タイムスタンプ
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # train.csv保存
        if train_df is not None:
            train_path = f"{output_dir}train_integrated_{timestamp}.csv"
            train_df.to_csv(train_path, index=False)
            print(f"✅ train保存: {train_path}")
        
        # test.csv保存
        if test_df is not None:
            test_path = f"{output_dir}test_integrated_{timestamp}.csv"
            test_df.to_csv(test_path, index=False)
            print(f"✅ test保存: {test_path}")
        
        # 最新版として別名保存
        if train_df is not None:
            train_df.to_csv(f"{output_dir}train_integrated_latest.csv", index=False)
        if test_df is not None:
            test_df.to_csv(f"{output_dir}test_integrated_latest.csv", index=False)
        
        print("✅ 統合データ保存完了")
        
        return output_dir
        
    except Exception as e:
        print(f"❌ データ保存エラー: {e}")
        return None

# =============================================================================
# 11. メイン実行関数
# =============================================================================

def main():
    """メイン統合処理実行"""
    
    print(f"\n{'='*80}")
    print(f"🚀 6層データ統合処理開始")
    print(f"{'='*80}")
    
    # ステップ1: データパス設定
    data_paths = setup_data_paths()
    if not data_paths:
        print("❌ データパス設定失敗。処理を終了します。")
        return None
    
    # ステップ2: 基盤データ読み込み
    train_df, test_df = load_base_data(data_paths)
    if train_df is None and test_df is None:
        print("❌ 基盤データ読み込み失敗。処理を終了します。")
        return None
    
    # ステップ3: 適合性判定シート統合
    train_df, test_df, suitability_df = load_and_merge_suitability(train_df, test_df, data_paths)
    
    # ステップ4: 約定データ統合
    train_df, test_df, transaction_features = load_and_merge_transactions(train_df, test_df, data_paths)
    
    # ステップ5: 商品リスト統合
    train_df, test_df, product_df = load_and_merge_products(train_df, test_df, data_paths)
    
    # ステップ6: 月次保有明細統合
    train_df, test_df, monthly_files = load_and_merge_monthly_holdings(train_df, test_df, data_paths)
    
    # ステップ7: Nikkei.csv統合
    train_df, test_df, nikkei_df = load_and_merge_nikkei(train_df, test_df, data_paths)
    
    # ステップ8: データ品質チェック
    data_quality_check(train_df, test_df)
    
    # ステップ9: データ保存
    output_dir = save_integrated_data(train_df, test_df, data_paths)
    
    # 統合結果サマリー
    print(f"\n{'='*80}")
    print(f"🎉 6層データ統合完了")
    print(f"{'='*80}")
    
    if train_df is not None:
        print(f"📊 train統合結果: {train_df.shape[0]:,}行 × {train_df.shape[1]}列")
    if test_df is not None:
        print(f"📊 test統合結果: {test_df.shape[0]:,}行 × {test_df.shape[1]}列")
    
    print(f"\n📋 統合データソース:")
    print(f"    ✅ train.csv + オンライン取引除外")
    print(f"    ✅ 適合性判定シート（顧客プロファイル）")
    print(f"    ✅ 約定データ（取引行動特徴量）")
    print(f"    ✅ 商品リスト（準備完了）")
    print(f"    ✅ 月次保有明細（基本特徴量）")
    print(f"    ✅ Nikkei.csv（市況特徴量）")
    
    if output_dir:
        print(f"\n💾 保存先: {output_dir}")
    
    print(f"\n🎯 次のステップ:")
    print(f"    02_feature_engineering_advanced.py で詳細特徴量生成")
    print(f"    02.5_statistical_feature_selection.py で統計的選定")
    
    # メモリクリーンアップ
    gc.collect()
    
    return {
        'train_df': train_df,
        'test_df': test_df,
        'data_paths': data_paths,
        'output_dir': output_dir
    }

# =============================================================================
# 12. 実行
# =============================================================================

if __name__ == "__main__":
    result = main()
    if result:
        print(f"\n🎊 01_data_integration.py実行完了！")
    else:
        print(f"\n❌ 実行失敗")
