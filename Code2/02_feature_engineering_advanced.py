# -*- coding: utf-8 -*-
"""
02_feature_engineering_advanced.py
Code2プロジェクト - 包括的特徴量生成

目的:
- 01で統合されたデータから60+候補特徴量を生成
- 5カテゴリ（A-E）の詳細特徴量エンジニアリング
- 統計的選定前の包括的特徴量セット構築
- Google Colaboratory環境最適化

特徴量カテゴリ:
A. 顧客プロファイル特徴量（年齢・経験・態度）
B. 取引行動特徴量（頻度・規模・損益）
C. 商品親和性特徴量（リスク・通貨・カテゴリ）
D. 時系列特徴量（トレンド・季節性・変動）
E. 市況連動特徴量（日経変動・ボラティリティ・乖離）

実行環境: Google Colaboratory
前提: 01_data_integration.py実行済み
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

# 日本語フォント設定（文字化け対策）
plt.rcParams['font.family'] = 'DejaVu Sans'
import matplotlib
try:
    # Google Colabでの日本語フォント設定
    import japanize_matplotlib
    print("✅ 日本語フォント設定完了（japanize_matplotlib）")
except ImportError:
    # フォールバック設定
    plt.rcParams['font.family'] = ['Arial Unicode MS', 'Hiragino Sans', 'Yu Gothic', 'Meiryo', 'Takao', 'IPAexGothic', 'IPAPGothic', 'VL PGothic', 'Noto Sans CJK JP']
    print("✅ 日本語フォント設定完了（フォールバック）")

# 統計ライブラリ
from scipy import stats
from sklearn.preprocessing import StandardScaler, LabelEncoder

print("=" * 80)
print("🔧 02_feature_engineering_advanced.py - 包括的特徴量生成 🎯")
print("=" * 80)

# Google Colaboratory環境での追加設定
try:
    # 日本語フォントインストール（必要に応じて）
    import subprocess
    import sys
    
    # japanize-matplotlibをインストール
    subprocess.check_call([sys.executable, "-m", "pip", "install", "japanize-matplotlib", "-q"])
    import japanize_matplotlib
    print("✅ japanize-matplotlib インストール・設定完了")
except Exception as e:
    print(f"ℹ️ japanize-matplotlib設定: {e}")
    print("📝 英語表記で可視化されます")

# =============================================================================
# 2. 統合済みデータ読み込み
# =============================================================================

def load_integrated_data():
    """01で統合済みデータ読み込み"""
    
    print("\n📂 統合済みデータ読み込み...")
    
    try:
        # 統合済みデータパス
        integrated_dir = "/content/drive/MyDrive/MDXQ/integrated/"
        
        # 最新版読み込み
        train_path = f"{integrated_dir}train_integrated_latest.csv"
        test_path = f"{integrated_dir}test_integrated_latest.csv"
        
        if os.path.exists(train_path):
            train_df = pd.read_csv(train_path)
            print(f"✅ train統合済み: {train_df.shape}")
        else:
            print("❌ train_integrated_latest.csv が見つかりません")
            print("💡 先に01_data_integration.py を実行してください")
            return None, None
        
        if os.path.exists(test_path):
            test_df = pd.read_csv(test_path)
            print(f"✅ test統合済み: {test_df.shape}")
        else:
            print("❌ test_integrated_latest.csv が見つかりません")
            return None, None
        
        # 基本統計確認
        print(f"\n📊 統合済みデータ概要:")
        print(f"    学習データ: {train_df.shape[0]:,}行 × {train_df.shape[1]}列")
        print(f"    テストデータ: {test_df.shape[0]:,}行 × {test_df.shape[1]}列")
        
        if 'y' in train_df.columns:
            y_ratio = train_df['y'].mean()
            print(f"    取引率: {y_ratio:.3f}")
        
        return train_df, test_df
        
    except Exception as e:
        print(f"❌ データ読み込みエラー: {e}")
        return None, None

# =============================================================================
# 3. カテゴリA: 顧客プロファイル特徴量
# =============================================================================

def create_customer_profile_features(df):
    """顧客プロファイル特徴量生成"""
    
    print("\n👤 A. 顧客プロファイル特徴量生成...")
    
    features_df = df.copy()
    feature_count = 0
    
    # A1. 年齢関連特徴量
    if '顧客年齢' in features_df.columns:
        # 年齢グループ
        features_df['年齢グループ'] = pd.cut(features_df['顧客年齢'], 
                                        bins=[0, 30, 40, 50, 60, 70, 100], 
                                        labels=['20代以下', '30代', '40代', '50代', '60代', '70代以上'])
        
        # 年齢の標準化
        features_df['年齢_標準化'] = StandardScaler().fit_transform(features_df[['顧客年齢']])
        
        # 高齢者フラグ（75歳以上）
        features_df['高齢者フラグ'] = (features_df['顧客年齢'] >= 75).astype(int)
        
        feature_count += 3
        print(f"    年齢関連特徴量: 3件")
    
    # A2. 投資経験関連特徴量
    if '投資経験スコア' in features_df.columns:
        # 経験レベル
        features_df['投資経験レベル'] = pd.cut(features_df['投資経験スコア'],
                                          bins=[-1, 0, 2, 5, 10], 
                                          labels=['未経験', '初心者', '中級', '上級'])
        
        # 経験多様性（スコアの標準化）
        features_df['投資経験_標準化'] = StandardScaler().fit_transform(features_df[['投資経験スコア']])
        
        # 経験豊富フラグ
        features_df['投資経験豊富フラグ'] = (features_df['投資経験スコア'] >= 5).astype(int)
        
        feature_count += 3
        print(f"    投資経験特徴量: 3件")
    
    # A3. 勧誘・コミュニケーション特徴量
    if '勧誘記録の具体性' in features_df.columns:
        # 勧誘品質スコア
        features_df['勧誘品質_高'] = (features_df['勧誘記録の具体性'] >= 4).astype(int)
        feature_count += 1
    
    if '内管の追加説明指示の有無' in features_df.columns:
        features_df['内管指示フラグ'] = features_df['内管の追加説明指示の有無'].fillna(0)
        feature_count += 1
    
    if '上司の同席有無' in features_df.columns:
        features_df['上司同席フラグ'] = features_df['上司の同席有無'].fillna(0)
        feature_count += 1
    
    if '親族の同席有無' in features_df.columns:
        features_df['親族同席フラグ'] = features_df['親族の同席有無'].fillna(0)
        feature_count += 1
    
    # A4. 年齢×経験の交互作用
    if '顧客年齢' in features_df.columns and '投資経験スコア' in features_df.columns:
        features_df['年齢×経験'] = features_df['顧客年齢'] * features_df['投資経験スコア']
        features_df['経験年数比'] = features_df['投資経験スコア'] / (features_df['顧客年齢'] - 20 + 1)  # 20歳から投資開始想定
        feature_count += 2
        print(f"    交互作用特徴量: 2件")
    
    # A5. 住所・投資方針（既存カテゴリカル変数）
    if '住所コード' in features_df.columns:
        # 住所をダミー変数化（上位カテゴリのみ）
        address_counts = features_df['住所コード'].value_counts()
        top_addresses = address_counts.head(10).index
        for addr in top_addresses:
            features_df[f'住所_{addr}'] = (features_df['住所コード'] == addr).astype(int)
            feature_count += 1
    
    if '投資方針' in features_df.columns:
        # 投資方針ダミー変数
        for policy in [1, 2, 3]:
            features_df[f'投資方針_{policy}'] = (features_df['投資方針'] == policy).astype(int)
            feature_count += 1
    
    print(f"    顧客プロファイル特徴量合計: {feature_count}件")
    
    return features_df

# =============================================================================
# 4. カテゴリB: 取引行動特徴量
# =============================================================================

def create_transaction_behavior_features(df):
    """取引行動特徴量生成"""
    
    print("\n💼 B. 取引行動特徴量生成...")
    
    features_df = df.copy()
    feature_count = 0
    
    # B1. 取引頻度・活発度特徴量
    if '取引回数' in features_df.columns:
        # 取引頻度レベル
        features_df['取引頻度レベル'] = pd.cut(features_df['取引回数'],
                                          bins=[-1, 0, 5, 20, 100], 
                                          labels=['なし', '低頻度', '中頻度', '高頻度'])
        
        # 取引活発フラグ
        features_df['取引活発フラグ'] = (features_df['取引回数'] >= 10).astype(int)
        
        # 取引回数の対数変換（歪み補正）
        features_df['取引回数_log'] = np.log1p(features_df['取引回数'])
        
        feature_count += 3
        print(f"    取引頻度特徴量: 3件")
    
    # B2. 取引金額特徴量
    amount_cols = ['平均取引金額', '最大取引金額']
    for col in amount_cols:
        if col in features_df.columns:
            # 金額レベル分類
            features_df[f'{col}_レベル'] = pd.cut(features_df[col],
                                              bins=[-1, 0, 1000000, 5000000, 50000000], 
                                              labels=['なし', '小額', '中額', '大額'])
            
            # 対数変換
            features_df[f'{col}_log'] = np.log1p(features_df[col])
            
            # 標準化
            features_df[f'{col}_標準化'] = StandardScaler().fit_transform(features_df[[col]])
            
            feature_count += 3
    
    # B3. 取引金額分散・リスク特徴量
    if '取引金額分散' in features_df.columns:
        # 分散の対数変換
        features_df['取引金額分散_log'] = np.log1p(features_df['取引金額分散'])
        
        # 高分散フラグ（リスク許容度指標）
        variance_threshold = features_df['取引金額分散'].quantile(0.75)
        features_df['高分散取引フラグ'] = (features_df['取引金額分散'] >= variance_threshold).astype(int)
        
        feature_count += 2
    
    # B4. 最終取引からの経過日数特徴量
    if '最終取引からの日数' in features_df.columns:
        # 休眠状態分類
        features_df['休眠状態'] = pd.cut(features_df['最終取引からの日数'],
                                    bins=[-1, 30, 90, 365, 9999], 
                                    labels=['最近', '1-3ヶ月', '3-12ヶ月', '1年超'])
        
        # 長期休眠フラグ
        features_df['長期休眠フラグ'] = (features_df['最終取引からの日数'] >= 365).astype(int)
        
        # 経過日数の対数変換
        features_df['最終取引経過日数_log'] = np.log1p(features_df['最終取引からの日数'])
        
        feature_count += 3
        print(f"    取引間隔特徴量: 3件")
    
    # B5. ゴール・ロスカット設定特徴量
    goal_losscut_cols = ['ゴール設定率', 'ロスカット設定率']
    for col in goal_losscut_cols:
        if col in features_df.columns:
            # 設定積極性
            features_df[f'{col}_高'] = (features_df[col] >= 0.5).astype(int)
            
            # 設定率の標準化
            features_df[f'{col}_標準化'] = StandardScaler().fit_transform(features_df[[col]])
            
            feature_count += 2
    
    # ゴール・ロスカット両方設定フラグ
    if 'ゴール設定率' in features_df.columns and 'ロスカット設定率' in features_df.columns:
        features_df['両方設定フラグ'] = ((features_df['ゴール設定率'] > 0) & 
                                   (features_df['ロスカット設定率'] > 0)).astype(int)
        feature_count += 1
    
    # B6. 売却損益特徴量
    if '売却損益率_平均' in features_df.columns:
        # 損益パフォーマンス分類
        features_df['損益パフォーマンス'] = pd.cut(features_df['売却損益率_平均'],
                                             bins=[-np.inf, -0.1, 0, 0.1, np.inf], 
                                             labels=['大損', '小損', '小益', '大益'])
        
        # 利益確定傾向フラグ
        features_df['利益確定傾向フラグ'] = (features_df['売却損益率_平均'] > 0).astype(int)
        
        # 損益率の標準化
        features_df['売却損益率_標準化'] = StandardScaler().fit_transform(features_df[['売却損益率_平均']])
        
        feature_count += 3
        print(f"    損益特徴量: 3件")
    
    print(f"    取引行動特徴量合計: {feature_count}件")
    
    return features_df

# =============================================================================
# 5. カテゴリC: 商品親和性特徴量（基本版）
# =============================================================================

def create_product_affinity_features(df):
    """商品親和性特徴量生成（基本版）"""
    
    print("\n🏢 C. 商品親和性特徴量生成（基本版）...")
    
    features_df = df.copy()
    feature_count = 0
    
    # C1. 基本投資額特徴量
    basic_amount_cols = ['取得価額', '時価価額', '評価損益']
    
    for col in basic_amount_cols:
        if col in features_df.columns:
            # 金額レベル分類
            features_df[f'{col}_レベル'] = pd.cut(features_df[col],
                                              bins=[-np.inf, 0, 1000000, 5000000, np.inf], 
                                              labels=['マイナス/ゼロ', '小額', '中額', '大額'])
            
            # 対数変換（正の値のみ）
            features_df[f'{col}_log'] = np.log1p(np.maximum(features_df[col], 0))
            
            # 標準化
            features_df[f'{col}_標準化'] = StandardScaler().fit_transform(features_df[[col]])
            
            feature_count += 3
    
    # C2. 評価損益関連特徴量
    if '取得価額' in features_df.columns and '時価価額' in features_df.columns:
        # 評価損益率計算
        features_df['評価損益率'] = (features_df['時価価額'] - features_df['取得価額']) / (features_df['取得価額'] + 1)
        
        # 損益状況分類
        features_df['損益状況'] = pd.cut(features_df['評価損益率'],
                                    bins=[-np.inf, -0.2, -0.05, 0.05, 0.2, np.inf], 
                                    labels=['大損', '小損', '均衡', '小益', '大益'])
        
        # 含み損フラグ
        features_df['含み損フラグ'] = (features_df['評価損益率'] < 0).astype(int)
        
        # 大幅含み損フラグ
        features_df['大幅含み損フラグ'] = (features_df['評価損益率'] < -0.2).astype(int)
        
        feature_count += 4
        print(f"    評価損益特徴量: 4件")
    
    # C3. 投資規模特徴量
    if '取得価額' in features_df.columns:
        # 投資規模分類
        features_df['投資規模'] = pd.cut(features_df['取得価額'],
                                    bins=[-1, 0, 500000, 2000000, 10000000, np.inf], 
                                    labels=['なし', '小規模', '中規模', '大規模', '超大規模'])
        
        # 大口投資家フラグ
        features_df['大口投資家フラグ'] = (features_df['取得価額'] >= 5000000).astype(int)
        
        feature_count += 2
    
    print(f"    商品親和性特徴量合計（基本版）: {feature_count}件")
    print(f"    ※詳細な商品特性統合は将来拡張予定")
    
    return features_df

# =============================================================================
# 6. カテゴリD: 時系列特徴量（保有明細活用）
# =============================================================================

def create_time_series_features(df):
    """時系列特徴量生成（保有明細活用）"""
    
    print("\n📅 D. 時系列特徴量生成（保有明細活用）...")
    
    features_df = df.copy()
    feature_count = 0
    
    # D1. 基本保有特徴量（01で生成済みのもの）
    holding_cols = ['保有総額', '保有商品数', '平均保有額', '総評価損益', '平均評価損益', '総取得価額']
    
    for col in holding_cols:
        if col in features_df.columns:
            # レベル分類
            if '総額' in col or '価額' in col:
                features_df[f'{col}_レベル'] = pd.cut(features_df[col],
                                                  bins=[-np.inf, 0, 1000000, 5000000, np.inf], 
                                                  labels=['なし', '小額', '中額', '大額'])
            elif '商品数' in col:
                features_df[f'{col}_レベル'] = pd.cut(features_df[col],
                                                  bins=[-1, 0, 3, 10, np.inf], 
                                                  labels=['なし', '少数', '中数', '多数'])
            
            # 対数変換
            features_df[f'{col}_log'] = np.log1p(np.maximum(features_df[col], 0))
            
            # 標準化
            features_df[f'{col}_標準化'] = StandardScaler().fit_transform(features_df[[col]])
            
            feature_count += 3
    
    # D2. 保有効率・分散投資特徴量
    if '保有総額' in features_df.columns and '保有商品数' in features_df.columns:
        # 商品当たり投資額
        features_df['商品当たり投資額'] = features_df['保有総額'] / (features_df['保有商品数'] + 1)
        
        # 分散投資度
        features_df['分散投資度'] = np.minimum(features_df['保有商品数'] / 10, 1)  # 0-1正規化
        
        # 集中投資フラグ
        features_df['集中投資フラグ'] = (features_df['保有商品数'] <= 2).astype(int)
        
        feature_count += 3
    
    # D3. 損益効率特徴量
    if '総評価損益' in features_df.columns and '総取得価額' in features_df.columns:
        # 総合収益率
        features_df['総合収益率'] = features_df['総評価損益'] / (features_df['総取得価額'] + 1)
        
        # 高収益フラグ
        features_df['高収益フラグ'] = (features_df['総合収益率'] > 0.1).astype(int)
        
        # 損失フラグ
        features_df['総合損失フラグ'] = (features_df['総合収益率'] < -0.05).astype(int)
        
        feature_count += 3
        print(f"    損益効率特徴量: 3件")
    
    # D4. 基準年月関連特徴量
    if '基準年月' in features_df.columns:
        # 基準年月を日付型に変換
        features_df['基準年月_date'] = pd.to_datetime(features_df['基準年月'])
        
        # 月情報
        features_df['基準月'] = features_df['基準年月_date'].dt.month
        
        # 四半期
        features_df['基準四半期'] = features_df['基準年月_date'].dt.quarter
        
        # 年度末近傍フラグ（3月）
        features_df['年度末フラグ'] = (features_df['基準月'] == 3).astype(int)
        
        # 年度始めフラグ（4月）
        features_df['年度始めフラグ'] = (features_df['基準月'] == 4).astype(int)
        
        feature_count += 5
        print(f"    時期特徴量: 5件")
    
    print(f"    時系列特徴量合計: {feature_count}件")
    print(f"    ※詳細な時系列変化は将来拡張予定（93ファイル活用）")
    
    return features_df

# =============================================================================
# 7. カテゴリE: 市況連動特徴量
# =============================================================================

def create_market_related_features(df):
    """市況連動特徴量生成"""
    
    print("\n📈 E. 市況連動特徴量生成...")
    
    features_df = df.copy()
    feature_count = 0
    
    # E1. 基本市況特徴量（01で生成済み）
    market_cols = ['日経平均_月末', '日経月次変動率_2022_03', '日経ボラティリティ_2022_03', 
                   '日経高値', '日経安値', '日経始値']
    
    for col in market_cols:
        if col in features_df.columns:
            # 標準化
            features_df[f'{col}_標準化'] = StandardScaler().fit_transform(features_df[[col]])
            feature_count += 1
    
    # E2. 市況vs個人損益の相関特徴量
    if '日経月次変動率_2022_03' in features_df.columns and '評価損益率' in features_df.columns:
        # 市況連動度（個人損益と市況変動の方向性）
        features_df['市況連動度'] = features_df['評価損益率'] * features_df['日経月次変動率_2022_03']
        
        # 市況逆張り指標（市況下落時の投資度）
        market_down = features_df['日経月次変動率_2022_03'] < 0
        features_df['市況逆張り指標'] = (market_down & (features_df['取得価額'] > 0)).astype(int)
        
        # 市況順張り指標（市況上昇時の投資度）
        market_up = features_df['日経月次変動率_2022_03'] > 0
        features_df['市況順張り指標'] = (market_up & (features_df['取得価額'] > 0)).astype(int)
        
        feature_count += 3
        print(f"    市況相関特徴量: 3件")
    
    # E3. 市況ボラティリティ関連特徴量
    if '日経ボラティリティ_2022_03' in features_df.columns:
        # 高ボラティリティ環境フラグ
        volatility_threshold = features_df['日経ボラティリティ_2022_03'].quantile(0.75)
        features_df['高ボラティリティ環境フラグ'] = (features_df['日経ボラティリティ_2022_03'] >= volatility_threshold).astype(int)
        
        feature_count += 1
    
    # E4. 市況水準関連特徴量
    if '日経平均_月末' in features_df.columns:
        # 市況水準分類
        features_df['市況水準'] = pd.cut(features_df['日経平均_月末'],
                                    bins=[0, 20000, 25000, 30000, np.inf], 
                                    labels=['低水準', '中低水準', '中高水準', '高水準'])
        
        # 高値圏フラグ
        features_df['市況高値圏フラグ'] = (features_df['日経平均_月末'] >= 28000).astype(int)
        
        feature_count += 2
    
    # E5. 市況変動感応度特徴量
    if '日経月次変動率_2022_03' in features_df.columns and '取引回数' in features_df.columns:
        # 市況変動と取引活発度の相関（簡易版）
        # 市況変動大きい時の取引傾向
        high_volatility = abs(features_df['日経月次変動率_2022_03']) > 0.05
        features_df['高変動時取引傾向'] = (high_volatility & (features_df['取引回数'] > 5)).astype(int)
        
        feature_count += 1
    
    print(f"    市況連動特徴量合計: {feature_count}件")
    
    return features_df

# =============================================================================
# 8. 特徴量統計サマリー・可視化
# =============================================================================

def feature_summary_and_visualization(df, target_col='y'):
    """生成特徴量の統計サマリー・可視化"""
    
    print("\n📊 特徴量統計サマリー...")
    
    # 数値特徴量とカテゴリカル特徴量の分離
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # 基本統計
    print(f"    数値特徴量: {len(numeric_cols)}件")
    print(f"    カテゴリカル特徴量: {len(categorical_cols)}件")
    print(f"    総特徴量: {len(numeric_cols) + len(categorical_cols)}件")
    
    # 欠損率確認
    missing_rates = (df.isnull().sum() / len(df) * 100).round(1)
    high_missing = missing_rates[missing_rates > 30]
    
    if len(high_missing) > 0:
        print(f"\n⚠️ 高欠損率特徴量 ({len(high_missing)}件):")
        for col, rate in high_missing.head(10).items():
            print(f"        {col}: {rate}%")
    else:
        print(f"\n✅ 高欠損率特徴量なし")
    
    # 目的変数との相関分析（数値特徴量のみ）
    if target_col in df.columns:
        print(f"\n🎯 目的変数との相関（上位10特徴量）:")
        
        correlations = df[numeric_cols].corrwith(df[target_col]).abs().sort_values(ascending=False)
        top_correlations = correlations.head(10)
        
        for feature, corr in top_correlations.items():
            if feature != target_col:
                print(f"        {feature}: {corr:.3f}")
    
    # 簡易可視化（上位相関特徴量）
    if target_col in df.columns and len(top_correlations) > 1:
        plt.figure(figsize=(12, 8))
        
        # 上位4特徴量のボックスプロット
        top_4_features = [f for f in top_correlations.head(5).index if f != target_col][:4]
        
        for i, feature in enumerate(top_4_features, 1):
            plt.subplot(2, 2, i)
            try:
                # seabornを使用してより安全に可視化
                sns.boxplot(data=df, x=target_col, y=feature, ax=plt.gca())
                plt.title(f'{feature} by {target_col}', fontsize=10)
            except Exception as e:
                print(f"    可視化スキップ（{feature}): {e}")
                plt.text(0.5, 0.5, f'Visualization\nSkipped\n{feature}', 
                        ha='center', va='center', transform=plt.gca().transAxes)
        
        plt.tight_layout()
        plt.show()
        print("✅ 特徴量可視化完了")
    
    return {
        'numeric_features': numeric_cols,
        'categorical_features': categorical_cols,
        'missing_rates': missing_rates,
        'correlations': correlations if target_col in df.columns else None
    }

# =============================================================================
# 9. 特徴量保存機能
# =============================================================================

def save_engineered_features(train_df, test_df):
    """特徴量エンジニアリング済みデータ保存"""
    
    print("\n💾 特徴量エンジニアリング済みデータ保存...")
    
    try:
        # 保存先ディレクトリ
        output_dir = "/content/drive/MyDrive/MDXQ/features/"
        os.makedirs(output_dir, exist_ok=True)
        
        # タイムスタンプ
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # train.csv保存
        if train_df is not None:
            train_path = f"{output_dir}train_features_{timestamp}.csv"
            train_df.to_csv(train_path, index=False)
            print(f"✅ train特徴量保存: {train_path}")
        
        # test.csv保存
        if test_df is not None:
            test_path = f"{output_dir}test_features_{timestamp}.csv"
            test_df.to_csv(test_path, index=False)
            print(f"✅ test特徴量保存: {test_path}")
        
        # 最新版として別名保存
        if train_df is not None:
            train_df.to_csv(f"{output_dir}train_features_latest.csv", index=False)
        if test_df is not None:
            test_df.to_csv(f"{output_dir}test_features_latest.csv", index=False)
        
        print("✅ 特徴量データ保存完了")
        
        return output_dir
        
    except Exception as e:
        print(f"❌ データ保存エラー: {e}")
        return None

# =============================================================================
# 10. メイン実行関数
# =============================================================================

def main():
    """メイン特徴量エンジニアリング実行"""
    
    print(f"\n{'='*80}")
    print(f"🔧 包括的特徴量エンジニアリング開始")
    print(f"{'='*80}")
    
    # ステップ1: 統合済みデータ読み込み
    train_df, test_df = load_integrated_data()
    if train_df is None or test_df is None:
        print("❌ 統合済みデータ読み込み失敗。01を先に実行してください。")
        return None
    
    # ステップ2-6: 5カテゴリ特徴量生成
    feature_functions = [
        create_customer_profile_features,    # A. 顧客プロファイル
        create_transaction_behavior_features, # B. 取引行動
        create_product_affinity_features,    # C. 商品親和性
        create_time_series_features,         # D. 時系列
        create_market_related_features       # E. 市況連動
    ]
    
    for func in feature_functions:
        print(f"\n実行中: {func.__name__}")
        train_df = func(train_df)
        test_df = func(test_df)
        
        # メモリ効率化
        gc.collect()
    
    # ステップ7: 特徴量統計サマリー
    train_summary = feature_summary_and_visualization(train_df)
    
    # ステップ8: 特徴量保存
    output_dir = save_engineered_features(train_df, test_df)
    
    # 完了サマリー
    print(f"\n{'='*80}")
    print(f"🎉 包括的特徴量エンジニアリング完了")
    print(f"{'='*80}")
    
    print(f"📊 最終結果:")
    print(f"    train特徴量: {train_df.shape[0]:,}行 × {train_df.shape[1]}列")
    print(f"    test特徴量: {test_df.shape[0]:,}行 × {test_df.shape[1]}列")
    print(f"    数値特徴量: {len(train_summary['numeric_features'])}件")
    print(f"    カテゴリカル特徴量: {len(train_summary['categorical_features'])}件")
    
    print(f"\n📋 生成特徴量カテゴリ:")
    print(f"    ✅ A. 顧客プロファイル特徴量")
    print(f"    ✅ B. 取引行動特徴量")
    print(f"    ✅ C. 商品親和性特徴量（基本版）")
    print(f"    ✅ D. 時系列特徴量（基本版）")
    print(f"    ✅ E. 市況連動特徴量")
    
    if output_dir:
        print(f"\n💾 保存先: {output_dir}")
    
    print(f"\n🎯 次のステップ:")
    print(f"    02.5_statistical_feature_selection.py で統計的特徴量選定")
    print(f"    統計的有意性検定により20-30特徴量に厳選")
    
    # メモリクリーンアップ
    gc.collect()
    
    return {
        'train_df': train_df,
        'test_df': test_df,
        'summary': train_summary,
        'output_dir': output_dir
    }

# =============================================================================
# 11. 実行
# =============================================================================

if __name__ == "__main__":
    result = main()
    if result:
        print(f"\n🎊 02_feature_engineering_advanced.py実行完了！")
    else:
        print(f"\n❌ 実行失敗")
