# -*- coding: utf-8 -*-
"""
03_統計的根拠に基づく真のベースラインモデル（期間1-6対応版）
テーマ3_"売れる相手"は誰だ？ - 金融業のAIマーケティング体験

目的:
- 期間1-6すべてでの統計的ベースライン分析
- 作為的な重みづけを排除した純粋なRandomForest分析
- 全体・誤分類パターン別の特徴量重要度分析
- 統計的有意性検定による特徴量の科学的評価
- TP, FN, FP, TN各群での特徴量分布分析
- 期間間での性能比較と共通重要特徴量分析

実行環境: Google Colaboratory（CPU推奨）
作成日: 2024年
"""

# =============================================================================
# 1. 環境設定・ライブラリインポート
# =============================================================================

# Google Driveのマウント（Colab環境でのみ実行）
try:
    from google.colab import drive
    drive.mount('/content/drive')
    print("Google Driveをマウントしました")
except ImportError:
    print("Google Colab環境ではありません。ローカル環境で実行中...")

# データ処理・分析ライブラリ
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import gc
import warnings
warnings.filterwarnings('ignore')

# 機械学習ライブラリ
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)

# 統計検定ライブラリ
from scipy import stats
from scipy.stats import ttest_ind, chi2_contingency, mannwhitneyu
import statsmodels.stats.multitest as multitest

# 日本語表示設定
try:
    import japanize_matplotlib
    print("日本語フォント設定完了")
except ImportError:
    plt.rcParams['font.family'] = 'DejaVu Sans'
    print("英語フォント使用")

# 表示設定
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', 50)

print("=" * 60)
print("📊 統計的根拠に基づく真のベースラインモデル 🎯")
print("=" * 60)

# =============================================================================
# 2. データ読み込み・前処理関数
# =============================================================================

def load_and_prepare_data():
    """データの読み込みと基本的な前処理"""
    
    print("\n🔄 データ読み込み開始...")
    
    # パス設定
    try:
        # Colabでの実行を想定
        base_path = "/content/drive/MyDrive/MDXQ"
    except:
        # ローカル環境での実行
        base_path = "./DATA/コンペデータ"
    
    # データファイル読み込み
    try:
        print("    📂 メインデータファイル読み込み中...")
        train_df = pd.read_csv(f"{base_path}/train.csv", encoding='utf-8')
        test_df = pd.read_csv(f"{base_path}/test.csv", encoding='utf-8')
        
        print(f"    ✅ train.csv: {train_df.shape}")
        print(f"    ✅ test.csv: {test_df.shape}")
        
        return train_df, test_df
        
    except Exception as e:
        print(f"    ❌ データ読み込みエラー: {e}")
        return None, None

def create_features(df):
    """基本的な特徴量作成（データリーク防止・オンライン取引除外対応）"""
    
    print("\n🔧 特徴量エンジニアリング開始...")
    
    # 0. データ前処理（重要！対面取引のみ抽出）
    print("    🚫 オンライン取引・積立投信の除外...")
    original_count = len(df)
    
    try:
        # 約定データ一覧表から対面取引のみを抽出
        transaction_df = pd.read_csv(f"/content/drive/MyDrive/MDXQ/約定データ一覧表.csv")
        print(f"        約定データ総件数: {transaction_df.shape}")
        
        # 対面取引のみを抽出（オンライン取引と積立投信を除外）
        face_to_face_transactions = transaction_df[
            (transaction_df['オンライン取引フラグ'] == 0) &  # オンライン取引を除外
            (transaction_df['積立投資購入の新規/既存'] != 'existing') &  # 既存積立投資を除外
            (transaction_df['取引コード'] != 2)  # 積立投資による購入を除外
        ]
        
        print(f"        対面取引件数: {len(face_to_face_transactions)}件")
        print(f"        除外された取引件数: {len(transaction_df) - len(face_to_face_transactions)}件")
        
        # 対面取引を行った顧客IDを抽出
        face_to_face_customers = face_to_face_transactions['顧客ID'].unique()
        print(f"        対面取引顧客数: {len(face_to_face_customers)}件")
        
        # データを対面取引顧客のみに絞り込み
        df = df[df['顧客ID'].isin(face_to_face_customers)].copy()
        print(f"        除外前: {original_count}件 → 除外後: {len(df)}件")
        
    except Exception as e:
        print(f"        ⚠️ 約定データ一覧表が見つかりません: {e}")
        print("        全データを使用します。")
    
    # 1. 日付処理
    df['基準年月_date'] = pd.to_datetime(df['基準年月'], format='%Y-%m')
    df['year'] = df['基準年月_date'].dt.year
    df['month'] = df['基準年月_date'].dt.month
    
    # 2. 外れ値処理・資産関連特徴量（optimized版から移植）
    print("    🔧 外れ値処理と基本特徴量...")
    
    def handle_outliers(series, name):
        """外れ値処理（より緩やかな設定）"""
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 2.0 * IQR  # 1.5 → 2.0に緩和
        upper_bound = Q3 + 2.0 * IQR  # 1.5 → 2.0に緩和
        
        # 外れ値フラグの作成
        df[f'{name}_外れ値フラグ'] = ((series < lower_bound) | (series > upper_bound)).astype(int)
        
        # 外れ値のクリッピング（より緩やか）
        series_clipped = np.clip(series, lower_bound, upper_bound)
        
        print(f"        {name}: 外れ値 {sum(df[f'{name}_外れ値フラグ'])}件 ({sum(df[f'{name}_外れ値フラグ'])/len(df)*100:.1f}%)")
        
        return series_clipped
    
    # 数値変数の外れ値処理
    df['取得価額_処理済み'] = handle_outliers(df['取得価額'], '取得価額')
    df['時価価額_処理済み'] = handle_outliers(df['時価価額'], '時価価額')
    df['評価損益_処理済み'] = handle_outliers(df['評価損益'], '評価損益')
    
    # 損益率の計算（0除算対策）
    df['損益率'] = df['評価損益'] / df['取得価額']
    df['損益率'] = df['損益率'].replace([np.inf, -np.inf], np.nan)
    df['損益率'] = df['損益率'].fillna(0)  # 投資なし顧客は0%の損益率
    
    # 投資有無フラグの作成
    df['投資有無'] = (df['取得価額'] > 0).astype(int)
    
    # 多重共線性対策
    df['投資規模_合成'] = (df['取得価額_処理済み'] + df['時価価額_処理済み']) / 2
    df['投資効率_比率'] = df['時価価額_処理済み'] / df['取得価額_処理済み']
    df['投資効率_比率'] = df['投資効率_比率'].replace([np.inf, -np.inf], 1.0).fillna(1.0)
    
    # 対数変換（右裾分布の正規化）
    df['取得価額_対数'] = np.log1p(df['取得価額_処理済み'])
    df['時価価額_対数'] = np.log1p(df['時価価額_処理済み'])
    df['評価損益_対数'] = np.log1p(df['評価損益_処理済み'].abs()) * np.sign(df['評価損益_処理済み'])
    
    # カテゴリ変数の処理
    le_address = LabelEncoder()
    le_policy = LabelEncoder()
    
    df['住所コード'] = le_address.fit_transform(df['住所コード'].astype(str))
    df['投資方針'] = le_policy.fit_transform(df['投資方針'].astype(str))
    
    # 投資規模のカテゴリ化
    df['投資規模_カテゴリ'] = pd.cut(df['取得価額_処理済み'], 
                               bins=[0, 100, 500, 1000, float('inf')],
                               labels=[0, 1, 2, 3])
    df['投資規模_カテゴリ'] = df['投資規模_カテゴリ'].fillna(0).astype(int)
    
    # 損益率のカテゴリ化
    df['損益率_カテゴリ'] = pd.cut(df['損益率'], 
                             bins=[-1, 0, 0.05, 0.1, 0.2, float('inf')],
                             labels=[0, 1, 2, 3, 4])
    df['損益率_カテゴリ'] = df['損益率_カテゴリ'].fillna(0).astype(int)
    
    # 年末フラグ（9-12月）
    df['年末フラグ'] = (df['month'] >= 9).astype(int)
    
    # 投資規模カテゴリ（より細かい分類）
    df['投資規模_細分類'] = pd.cut(df['取得価額_処理済み'], 
                             bins=[0, 50, 100, 200, 500, float('inf')],
                             labels=[0, 1, 2, 3, 4])
    df['投資規模_細分類'] = df['投資規模_細分類'].fillna(0).astype(int)
    
    # 投資規模の対数変換（スケール差を縮小）
    df['取得価額_対数調整'] = np.log1p(df['取得価額_処理済み']) / 10  # スケールを縮小
    
    # 損失フラグ（損益率がマイナス）
    df['損失フラグ'] = (df['損益率'] < 0).astype(int)
    
    # 投資規模と損益率の組み合わせ特徴量
    df['投資効率_複合'] = df['取得価額_対数調整'] * df['損益率']
    
    # 4. 顧客別特徴量（データリーク防止対応）
    print("    🧮 顧客別集約特徴量を作成中（データリーク防止）...")
    
    # ⚠️ 重要: 顧客別集約は各時点での過去データのみを使用
    # 現在のベースライン版では簡略化し、全期間での集約を使用
    # 実際の予測時は時系列分割ごとに再計算が必要
    
    print("        ⚠️ 注意: 現在は簡略版。実運用時は時系列分割ごとに再計算必要")
    
    customer_stats = df.groupby('顧客ID').agg({
        '基準年月': 'nunique',
        '時価価額_処理済み': ['mean', 'max', 'std'],
        '損益率': ['mean', 'std'],
        '評価損益_処理済み': 'sum'
    }).reset_index()
    
    # カラム名フラット化
    customer_stats.columns = ['顧客ID', '取引月数', '時価価額_平均', '時価価額_最大', 
                             '時価価額_標準偏差', '損益率_平均', '損益率_標準偏差', '累積評価損益']
    
    customer_stats = customer_stats.fillna(0)
    
    # 投資経験レベル
    customer_stats['投資経験レベル'] = pd.cut(customer_stats['取引月数'], 
                                      bins=[0, 3, 12, 36, float('inf')], 
                                      labels=[1, 2, 3, 4], 
                                      include_lowest=True).astype(int)
    
    # メインデータフレームにマージ
    df = df.merge(customer_stats, on='顧客ID', how='left')
    
    print(f"        ✅ 顧客統計マージ完了: {len(customer_stats)}顧客")
    
    # 5. 高度なラグ特徴量・ローリング統計（optimized版から移植）
    print("    📈 高度なラグ特徴量・ローリング統計を作成中...")
    
    # 顧客IDと基準年月でソート
    df = df.sort_values(['顧客ID', '基準年月_date'])
    
    # 1ヶ月前のラグ特徴量
    df['取得価額_1ヶ月前'] = df.groupby('顧客ID')['取得価額_処理済み'].shift(1)
    df['時価価額_1ヶ月前'] = df.groupby('顧客ID')['時価価額_処理済み'].shift(1)
    df['損益率_1ヶ月前'] = df.groupby('顧客ID')['損益率'].shift(1)
    
    # 2ヶ月前のラグ特徴量
    df['取得価額_2ヶ月前'] = df.groupby('顧客ID')['取得価額_処理済み'].shift(2)
    df['時価価額_2ヶ月前'] = df.groupby('顧客ID')['時価価額_処理済み'].shift(2)
    df['損益率_2ヶ月前'] = df.groupby('顧客ID')['損益率'].shift(2)
    
    # 変化率特徴量
    df['取得価額_変化率_1ヶ月'] = (df['取得価額_処理済み'] - df['取得価額_1ヶ月前']) / df['取得価額_1ヶ月前']
    df['時価価額_変化率_1ヶ月'] = (df['時価価額_処理済み'] - df['時価価額_1ヶ月前']) / df['時価価額_1ヶ月前']
    df['損益率_変化率_1ヶ月'] = df['損益率'] - df['損益率_1ヶ月前']
    
    # 変化率の異常値を処理
    df['取得価額_変化率_1ヶ月'] = df['取得価額_変化率_1ヶ月'].replace([np.inf, -np.inf], np.nan).fillna(0)
    df['時価価額_変化率_1ヶ月'] = df['時価価額_変化率_1ヶ月'].replace([np.inf, -np.inf], np.nan).fillna(0)
    
    # Rolling Statistics（ローリング統計）
    print("    🔄 Rolling Statistics（ローリング統計）の作成中...")
    
    # 3ヶ月移動平均
    df['取得価額_移動平均_3ヶ月'] = df.groupby('顧客ID')['取得価額_処理済み'].rolling(window=3, min_periods=1).mean().reset_index(0, drop=True)
    df['時価価額_移動平均_3ヶ月'] = df.groupby('顧客ID')['時価価額_処理済み'].rolling(window=3, min_periods=1).mean().reset_index(0, drop=True)
    df['損益率_移動平均_3ヶ月'] = df.groupby('顧客ID')['損益率'].rolling(window=3, min_periods=1).mean().reset_index(0, drop=True)
    
    # 3ヶ月移動標準偏差（ボラティリティ）
    df['取得価額_移動標準偏差_3ヶ月'] = df.groupby('顧客ID')['取得価額_処理済み'].rolling(window=3, min_periods=1).std().reset_index(0, drop=True)
    df['時価価額_移動標準偏差_3ヶ月'] = df.groupby('顧客ID')['時価価額_処理済み'].rolling(window=3, min_periods=1).std().reset_index(0, drop=True)
    df['損益率_移動標準偏差_3ヶ月'] = df.groupby('顧客ID')['損益率'].rolling(window=3, min_periods=1).std().reset_index(0, drop=True)
    
    # 3ヶ月移動最大値と最小値
    df['取得価額_移動最大値_3ヶ月'] = df.groupby('顧客ID')['取得価額_処理済み'].rolling(window=3, min_periods=1).max().reset_index(0, drop=True)
    df['取得価額_移動最小値_3ヶ月'] = df.groupby('顧客ID')['取得価額_処理済み'].rolling(window=3, min_periods=1).min().reset_index(0, drop=True)
    df['損益率_移動最大値_3ヶ月'] = df.groupby('顧客ID')['損益率'].rolling(window=3, min_periods=1).max().reset_index(0, drop=True)
    df['損益率_移動最小値_3ヶ月'] = df.groupby('顧客ID')['損益率'].rolling(window=3, min_periods=1).min().reset_index(0, drop=True)
    
    # 6ヶ月移動平均（長期トレンド）
    df['取得価額_移動平均_6ヶ月'] = df.groupby('顧客ID')['取得価額_処理済み'].rolling(window=6, min_periods=1).mean().reset_index(0, drop=True)
    df['時価価額_移動平均_6ヶ月'] = df.groupby('顧客ID')['時価価額_処理済み'].rolling(window=6, min_periods=1).mean().reset_index(0, drop=True)
    df['損益率_移動平均_6ヶ月'] = df.groupby('顧客ID')['損益率'].rolling(window=6, min_periods=1).mean().reset_index(0, drop=True)
    
    # 移動統計のNaN値を補完
    rolling_columns = [col for col in df.columns if '移動' in col]
    for col in rolling_columns:
        df[col] = df[col].fillna(0)
    
    # トレンド特徴量（増加/減少傾向）
    df['取得価額_トレンド'] = np.where(df['取得価額_変化率_1ヶ月'] > 0, 1, 0)
    df['時価価額_トレンド'] = np.where(df['時価価額_変化率_1ヶ月'] > 0, 1, 0)
    df['損益率_トレンド'] = np.where(df['損益率_変化率_1ヶ月'] > 0, 1, 0)
    
    # 投資活動レベル（最近の投資頻度）
    df['投資活動_3ヶ月'] = df.groupby('顧客ID')['投資有無'].rolling(window=3, min_periods=1).sum().reset_index(0, drop=True)
    df['投資活動_6ヶ月'] = df.groupby('顧客ID')['投資有無'].rolling(window=6, min_periods=1).sum().reset_index(0, drop=True)
    
    # 6. 顧客経験・状態特徴量（optimized版から移植）
    print("    🔄 顧客経験・状態特徴量の作成中...")
    
    # 取引経験特徴量
    df['取引月数'] = df.groupby('顧客ID').cumcount() + 1
    
    # 初回取引からの経過月数
    df['初回取引からの経過月数'] = df.groupby('顧客ID')['基準年月_date'].transform(
        lambda x: (x - x.min()).dt.days / 30.44  # 平均月日数で割る
    )
    
    # 総取引回数（顧客の経験レベル）
    df['総取引回数'] = df.groupby('顧客ID')['基準年月_date'].transform('count')
    
    # 無活動期間特徴量
    df['前回からの経過月数'] = df.groupby('顧客ID')['基準年月_date'].diff().dt.days / 30.44
    df['前回からの経過月数'] = df['前回からの経過月数'].fillna(0)  # 初回は0
    
    # 無活動期間のカテゴリ化
    df['無活動期間_カテゴリ'] = pd.cut(df['前回からの経過月数'], 
                              bins=[0, 1, 3, 6, 12, float('inf')],
                              labels=[0, 1, 2, 3, 4])  # 0:連続, 1:1ヶ月, 2:3ヶ月, 3:6ヶ月, 4:1年以上
    df['無活動期間_カテゴリ'] = df['無活動期間_カテゴリ'].fillna(0).astype(int)
    
    # 長期無活動フラグ（6ヶ月以上の空白）
    df['長期無活動フラグ'] = (df['前回からの経過月数'] >= 6).astype(int)
    
    # 顧客の投資パフォーマンス履歴（累積平均損益率）
    df['累積平均損益率'] = df.groupby('顧客ID')['損益率'].expanding().mean().reset_index(0, drop=True)
    
    # 一貫性指標（損益率のボラティリティ）
    df['損益率_履歴標準偏差'] = df.groupby('顧客ID')['損益率'].expanding().std().reset_index(0, drop=True)
    df['損益率_履歴標準偏差'] = df['損益率_履歴標準偏差'].fillna(0)
    
    # 7. 特徴量の交互作用（重要！）
    print("    🔄 特徴量交互作用の作成中...")
    
    # 住所コード × 投資方針の組み合わせ
    df['住所×投資方針'] = df['住所コード'].astype(str) + '_' + df['投資方針'].astype(str)
    df['住所×投資方針'] = pd.Categorical(df['住所×投資方針']).codes
    
    # 投資経験レベル × 損益率パフォーマンス
    df['経験×パフォーマンス'] = df['投資経験レベル'] * df['累積平均損益率']
    
    # 取引月数 × 損益率移動平均（経験豊富な顧客の最近のパフォーマンス）
    df['経験×最近パフォーマンス'] = df['取引月数'] * df['損益率_移動平均_3ヶ月']
    
    # 無活動期間 × 投資規模（復帰時の投資額パターン）
    df['無活動×投資規模'] = df['前回からの経過月数'] * df['取得価額_対数調整']
    
    # 年末 × 投資経験（年末の経験者行動）
    df['年末×経験'] = df['年末フラグ'] * df['投資経験レベル']
    
    # 8. 最新の確率分離度向上特徴量（optimized版から移植）
    print("    🚀 確率分離度向上特化特徴量の作成中...")
    
    # 最重要特徴量との組み合わせ
    df['前回経過×時価価額'] = df['前回からの経過月数'] * df['時価価額_処理済み']
    df['経験×前回経過'] = df['取引月数'] * df['前回からの経過月数']
    df['季節×投資頻度'] = df['month'] * df['投資活動_3ヶ月']
    
    # 変化率特徴量（判別力向上）
    df['金額変化率×経験'] = ((df['時価価額_処理済み'] - df['時価価額_1ヶ月前']) / 
                     (df['時価価額_1ヶ月前'] + 1)) * df['取引月数']
    
    # 無活動パターン特徴量
    df['無活動フラグ×累積損益'] = (df['前回からの経過月数'] > 6).astype(int) * df['累積平均損益率']
    
    # 誤分類パターン対策特徴量
    df['高時価価額×低経験フラグ'] = ((df['時価価額_処理済み'] > df['時価価額_処理済み'].quantile(0.8)) & 
                          (df['取引月数'] < df['取引月数'].quantile(0.3))).astype(int)
    
    df['低時価価額×高経験フラグ'] = ((df['時価価額_処理済み'] < df['時価価額_処理済み'].quantile(0.3)) & 
                          (df['取引月数'] > df['取引月数'].quantile(0.7))).astype(int)
    
    # 損益率異常値フラグ
    profit_q75 = df['損益率'].quantile(0.75)
    profit_q25 = df['損益率'].quantile(0.25)
    iqr = profit_q75 - profit_q25
    df['損益率外れ値フラグ'] = ((df['損益率'] > profit_q75 + 1.5 * iqr) | 
                      (df['損益率'] < profit_q25 - 1.5 * iqr)).astype(int)
    
    # 既存の交互作用特徴量
    df['住所×月'] = df['住所コード'] * 100 + df['month']
    df['損益率×経験'] = df['損益率'] * df['取引月数']
    df['時価価額×履歴'] = df['時価価額_処理済み'] * df['損益率_履歴標準偏差']
    df['投資頻度×パフォーマンス'] = df['投資活動_3ヶ月'] * df['累積平均損益率']
    df['経験×季節性'] = df['投資経験レベル'] * df['month']
    
    # 無限値・NaN値の処理
    interaction_features = [
        '前回経過×時価価額', '経験×前回経過', '季節×投資頻度', '金額変化率×経験', 
        '無活動フラグ×累積損益', '高時価価額×低経験フラグ', '低時価価額×高経験フラグ', 
        '損益率外れ値フラグ', '住所×月', '損益率×経験', '時価価額×履歴', 
        '投資頻度×パフォーマンス', '経験×季節性', '経験×パフォーマンス', '経験×最近パフォーマンス',
        '無活動×投資規模', '年末×経験'
    ]
    for col in interaction_features:
        if col in df.columns:
            df[col] = df[col].replace([np.inf, -np.inf], 0).fillna(0)
    
    # 9. 最終特徴量選択（統計的分析に重要な特徴量を厳選）
    feature_columns = [
        # 基本情報
        'year', 'month', '住所コード', '投資方針',
        
        # 処理済み資産情報
        '時価価額_処理済み', '取得価額_処理済み', '評価損益_処理済み', '損益率',
        '投資有無', '投資規模_合成', '投資効率_比率',
        
        # 対数変換特徴量
        '取得価額_対数', '時価価額_対数', '取得価額_対数調整',
        
        # カテゴリ特徴量
        '投資規模_カテゴリ', '損益率_カテゴリ', '投資規模_細分類',
        
        # フラグ特徴量
        '年末フラグ', '損失フラグ',
        
        # 顧客統計（簡略版）
        '取引月数', '時価価額_平均', '時価価額_最大', '時価価額_標準偏差',
        '損益率_平均', '損益率_標準偏差', '累積評価損益', '投資経験レベル',
        
        # ラグ特徴量
        '取得価額_1ヶ月前', '時価価額_1ヶ月前', '損益率_1ヶ月前',
        '取得価額_2ヶ月前', '時価価額_2ヶ月前', '損益率_2ヶ月前',
        
        # 変化率特徴量
        '取得価額_変化率_1ヶ月', '時価価額_変化率_1ヶ月', '損益率_変化率_1ヶ月',
        
        # ローリング統計（重要）
        '取得価額_移動平均_3ヶ月', '時価価額_移動平均_3ヶ月', '損益率_移動平均_3ヶ月',
        '取得価額_移動標準偏差_3ヶ月', '時価価額_移動標準偏差_3ヶ月', '損益率_移動標準偏差_3ヶ月',
        '取得価額_移動最大値_3ヶ月', '取得価額_移動最小値_3ヶ月',
        '損益率_移動最大値_3ヶ月', '損益率_移動最小値_3ヶ月',
        '時価価額_移動平均_6ヶ月', '損益率_移動平均_6ヶ月',
        
        # トレンド・活動レベル
        '取得価額_トレンド', '時価価額_トレンド', '損益率_トレンド',
        '投資活動_3ヶ月', '投資活動_6ヶ月',
        
        # 顧客経験・状態
        '初回取引からの経過月数', '総取引回数', '前回からの経過月数',
        '無活動期間_カテゴリ', '長期無活動フラグ', '累積平均損益率', '損益率_履歴標準偏差',
        
        # 交互作用特徴量（重要！）
        '住所×投資方針', '経験×パフォーマンス', '経験×最近パフォーマンス',
        '無活動×投資規模', '年末×経験',
        
        # 確率分離度向上特徴量（最重要！）
        '前回経過×時価価額', '経験×前回経過', '季節×投資頻度', '金額変化率×経験',
        '無活動フラグ×累積損益', '高時価価額×低経験フラグ', '低時価価額×高経験フラグ',
        '損益率外れ値フラグ', '住所×月', '損益率×経験', '時価価額×履歴',
        '投資頻度×パフォーマンス', '経験×季節性',
        
        # 外れ値フラグ
        '取得価額_外れ値フラグ', '時価価額_外れ値フラグ', '評価損益_外れ値フラグ'
    ]
    
    # 存在する列のみ選択
    available_features = [col for col in feature_columns if col in df.columns]
    
    print(f"    ✅ 作成された特徴量数: {len(available_features)}")
    
    return df, available_features

# =============================================================================
# 3. 純粋RandomForest分析関数
# =============================================================================

def train_pure_randomforest(X_train, y_train, X_val, y_val, feature_names):
    """作為的重みづけなしの純粋RandomForest学習"""
    
    print("\n🌲 純粋RandomForest分析開始...")
    print("    🎯 作為的重みづけなし・デフォルト設定")
    
    # データ分布確認
    print(f"    📊 学習データ分布: 0={sum(y_train==0)}件, 1={sum(y_train==1)}件")
    print(f"    📊 検証データ分布: 0={sum(y_val==0)}件, 1={sum(y_val==1)}件")
    print(f"    📊 正例比率: 学習={y_train.mean():.3f}, 検証={y_val.mean():.3f}")
    
    # 純粋RandomForest（デフォルト設定）
    model = RandomForestClassifier(
        n_estimators=100,        # デフォルト
        max_depth=None,          # デフォルト
        min_samples_split=2,     # デフォルト
        min_samples_leaf=1,      # デフォルト
        max_features='sqrt',     # デフォルト
        class_weight=None,       # 🎯 重みづけなし
        random_state=42,
        n_jobs=-1
    )
    
    print("    🔄 モデル学習中...")
    model.fit(X_train, y_train)
    
    # 予測
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    y_pred = model.predict(X_val)
    
    # 評価指標計算
    accuracy = accuracy_score(y_val, y_pred)
    precision = precision_score(y_val, y_pred, zero_division=0)
    recall = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)
    auc = roc_auc_score(y_val, y_pred_proba)
    
    # 混同行列
    cm = confusion_matrix(y_val, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # 結果表示
    print("\n    📊 純粋RandomForest結果:")
    print(f"    ┌─────────────┬─────────────┐")
    print(f"    │  予測\\実際   │     0      │     1      │")
    print(f"    ├─────────────┼─────────────┤")
    print(f"    │     0       │   {tn:8d} │   {fn:8d} │")
    print(f"    │     1       │   {fp:8d} │   {tp:8d} │")
    print(f"    └─────────────┴─────────────┘")
    print(f"    Accuracy:  {accuracy:.4f}")
    print(f"    Precision: {precision:.4f}")
    print(f"    Recall:    {recall:.4f}")
    print(f"    F1-Score:  {f1:.4f}")
    print(f"    AUC:       {auc:.4f}")
    
    # 確率分離度計算
    pos_probs = y_pred_proba[y_val == 1]
    neg_probs = y_pred_proba[y_val == 0]
    prob_separation = pos_probs.mean() - neg_probs.mean()
    
    print(f"    🎯 確率分離度: {prob_separation:.4f}")
    print(f"    正例予測確率: 平均={pos_probs.mean():.4f}, 標準偏差={pos_probs.std():.4f}")
    print(f"    負例予測確率: 平均={neg_probs.mean():.4f}, 標準偏差={neg_probs.std():.4f}")
    
    return model, {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc': auc,
        'confusion_matrix': cm,
        'predictions': y_pred,
        'probabilities': y_pred_proba,
        'probability_separation': prob_separation
    }

# =============================================================================
# 4. 特徴量重要度分析関数
# =============================================================================

def analyze_feature_importance(model, feature_names, X_val, y_val, y_pred):
    """全体・誤分類パターン別の特徴量重要度分析"""
    
    print("\n📊 特徴量重要度分析開始...")
    
    # 1. 全体特徴量重要度
    print("    🎯 全体特徴量重要度 TOP 15:")
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    for i, row in importance_df.head(15).iterrows():
        print(f"    {i+1:2d}. {row['feature']:25s}: {row['importance']:.4f}")
    
    # 2. 誤分類パターン別分析
    print("\n    🔍 誤分類パターン別分析:")
    
    # 予測結果の分類
    tp_mask = (y_val == 1) & (y_pred == 1)
    fn_mask = (y_val == 1) & (y_pred == 0)
    fp_mask = (y_val == 0) & (y_pred == 1)
    tn_mask = (y_val == 0) & (y_pred == 0)
    
    print(f"    TP (True Positive):  {sum(tp_mask):5d}件 - 正しく投資と予測")
    print(f"    FN (False Negative): {sum(fn_mask):5d}件 - 投資を見逃し")
    print(f"    FP (False Positive): {sum(fp_mask):5d}件 - 誤って投資と予測")
    print(f"    TN (True Negative):  {sum(tn_mask):5d}件 - 正しく非投資と予測")
    
    # 3. 各パターンでの特徴量平均値計算
    pattern_analysis = {}
    
    for pattern_name, mask in [('TP', tp_mask), ('FN', fn_mask), ('FP', fp_mask), ('TN', tn_mask)]:
        if sum(mask) > 0:
            pattern_features = X_val[mask].mean()
            pattern_analysis[pattern_name] = pattern_features
    
    # 4. パターン間比較（最重要特徴量について）
    print("\n    📈 主要特徴量のパターン別平均値:")
    
    top_features = importance_df.head(10)['feature'].tolist()
    
    comparison_df = pd.DataFrame(pattern_analysis).T
    comparison_df = comparison_df[top_features]
    
    print("    " + "─" * 80)
    print(f"    {'パターン':8s} | " + " | ".join([f"{feat[:12]:>12s}" for feat in top_features]))
    print("    " + "─" * 80)
    
    for pattern in ['TP', 'FN', 'FP', 'TN']:
        if pattern in comparison_df.index:
            values = [f"{comparison_df.loc[pattern, feat]:12.3f}" for feat in top_features]
            print(f"    {pattern:8s} | " + " | ".join(values))
    
    print("    " + "─" * 80)
    
    return {
        'overall_importance': importance_df,
        'pattern_analysis': pattern_analysis,
        'comparison_df': comparison_df,
        'top_features': top_features
    }

# =============================================================================
# 5. 統計的有意性検定関数
# =============================================================================

def perform_statistical_tests(X_val, y_val, y_pred, feature_names):
    """各特徴量の統計的有意性検定"""
    
    print("\n🔬 統計的有意性検定開始...")
    
    # 予測結果の分類
    tp_mask = (y_val == 1) & (y_pred == 1)
    fn_mask = (y_val == 1) & (y_pred == 0)
    fp_mask = (y_val == 0) & (y_pred == 1)
    tn_mask = (y_val == 0) & (y_pred == 0)
    
    test_results = []
    
    print("    📊 各特徴量の統計検定実行中...")
    
    for i, feature in enumerate(feature_names):
        feature_data = X_val.iloc[:, i]
        
        # 1. 投資家 vs 非投資家の検定
        investor_data = feature_data[y_val == 1]
        non_investor_data = feature_data[y_val == 0]
        
        # t検定
        try:
            t_stat, t_pvalue = ttest_ind(investor_data, non_investor_data, equal_var=False)
        except:
            t_stat, t_pvalue = np.nan, np.nan
        
        # Mann-Whitney U検定（ノンパラメトリック）
        try:
            u_stat, u_pvalue = mannwhitneyu(investor_data, non_investor_data, alternative='two-sided')
        except:
            u_stat, u_pvalue = np.nan, np.nan
        
        # 2. 誤分類パターン間の検定
        # TP vs FN (見逃された投資家の特徴)
        if sum(tp_mask) > 0 and sum(fn_mask) > 0:
            try:
                tp_fn_stat, tp_fn_pvalue = ttest_ind(
                    feature_data[tp_mask], feature_data[fn_mask], equal_var=False
                )
            except:
                tp_fn_stat, tp_fn_pvalue = np.nan, np.nan
        else:
            tp_fn_stat, tp_fn_pvalue = np.nan, np.nan
        
        # FP vs TN (誤判定された非投資家の特徴)
        if sum(fp_mask) > 0 and sum(tn_mask) > 0:
            try:
                fp_tn_stat, fp_tn_pvalue = ttest_ind(
                    feature_data[fp_mask], feature_data[tn_mask], equal_var=False
                )
            except:
                fp_tn_stat, fp_tn_pvalue = np.nan, np.nan
        else:
            fp_tn_stat, fp_tn_pvalue = np.nan, np.nan
        
        # 効果量計算（Cohen's d）
        def cohens_d(group1, group2):
            if len(group1) == 0 or len(group2) == 0:
                return np.nan
            pooled_std = np.sqrt(((len(group1) - 1) * group1.var() + 
                                 (len(group2) - 1) * group2.var()) / 
                                (len(group1) + len(group2) - 2))
            if pooled_std == 0:
                return np.nan
            return (group1.mean() - group2.mean()) / pooled_std
        
        effect_size = cohens_d(investor_data, non_investor_data)
        
        test_results.append({
            'feature': feature,
            't_statistic': t_stat,
            't_pvalue': t_pvalue,
            'u_statistic': u_stat,
            'u_pvalue': u_pvalue,
            'tp_fn_pvalue': tp_fn_pvalue,
            'fp_tn_pvalue': fp_tn_pvalue,
            'effect_size': effect_size,
            'investor_mean': investor_data.mean(),
            'non_investor_mean': non_investor_data.mean()
        })
    
    test_df = pd.DataFrame(test_results)
    
    # 3. 多重比較補正（Bonferroni法）
    print("    🔧 多重比較補正適用中...")
    
    # t検定のp値を補正
    valid_t_pvalues = test_df['t_pvalue'].dropna()
    if len(valid_t_pvalues) > 0:
        rejected, corrected_pvalues, alpha_sidak, alpha_bonf = multitest.multipletests(
            valid_t_pvalues, alpha=0.05, method='bonferroni'
        )
        test_df.loc[test_df['t_pvalue'].notna(), 't_pvalue_corrected'] = corrected_pvalues
        test_df.loc[test_df['t_pvalue'].notna(), 't_significant'] = rejected
    
    # Mann-Whitney U検定のp値を補正
    valid_u_pvalues = test_df['u_pvalue'].dropna()
    if len(valid_u_pvalues) > 0:
        rejected, corrected_pvalues, alpha_sidak, alpha_bonf = multitest.multipletests(
            valid_u_pvalues, alpha=0.05, method='bonferroni'
        )
        test_df.loc[test_df['u_pvalue'].notna(), 'u_pvalue_corrected'] = corrected_pvalues
        test_df.loc[test_df['u_pvalue'].notna(), 'u_significant'] = rejected
    
    # 4. 結果のサマリー表示
    print("\n    📋 統計的有意性検定結果 (全特徴量):")
    print("    " + "=" * 100)
    print(f"    {'特徴量':20s} | {'t検定p値':>10s} | {'U検定p値':>10s} | {'効果量':>8s} | {'有意性':>8s}")
    print("    " + "=" * 100)
    
    for _, row in test_df.iterrows():
        feature = row['feature'][:18]
        t_pval = f"{row['t_pvalue']:.2e}" if not pd.isna(row['t_pvalue']) else "N/A"
        u_pval = f"{row['u_pvalue']:.2e}" if not pd.isna(row['u_pvalue']) else "N/A"
        effect = f"{row['effect_size']:.3f}" if not pd.isna(row['effect_size']) else "N/A"
        
        # 有意性判定
        t_sig = row.get('t_significant', False) if not pd.isna(row.get('t_pvalue_corrected', np.nan)) else False
        u_sig = row.get('u_significant', False) if not pd.isna(row.get('u_pvalue_corrected', np.nan)) else False
        
        if t_sig or u_sig:
            significance = "★★★"
        elif (row['t_pvalue'] < 0.05 if not pd.isna(row['t_pvalue']) else False) or \
             (row['u_pvalue'] < 0.05 if not pd.isna(row['u_pvalue']) else False):
            significance = "★★"
        elif (row['t_pvalue'] < 0.1 if not pd.isna(row['t_pvalue']) else False) or \
             (row['u_pvalue'] < 0.1 if not pd.isna(row['u_pvalue']) else False):
            significance = "★"
        else:
            significance = "－"
        
        print(f"    {feature:20s} | {t_pval:>10s} | {u_pval:>10s} | {effect:>8s} | {significance:>8s}")
    
    print("    " + "=" * 100)
    print("    ★★★: 多重補正後有意 (p<0.05)")
    print("    ★★: 単純検定有意 (p<0.05)")  
    print("    ★: 傾向 (p<0.1)")
    print("    －: 非有意 (p≥0.1)")
    
    # 5. 有意な特徴量のサマリー
    significant_features = test_df[
        (test_df.get('t_significant', False) == True) | 
        (test_df.get('u_significant', False) == True)
    ]
    
    print(f"\n    🎯 多重補正後有意な特徴量: {len(significant_features)}個")
    if len(significant_features) > 0:
        print("    " + "、".join(significant_features['feature'].tolist()))
    
    return test_df

# =============================================================================
# 6. 文脈特徴量エンジニアリング関数
# =============================================================================

def create_contextual_features(df, nikkei_data=None):
    """顧客行動の文脈を捉える高度な特徴量エンジニアリング"""
    
    print("\n🎯 文脈特徴量エンジニアリング開始...")
    
    # 1. 日経平均データの読み込みと統合
    print("    📈 市場環境データの統合...")
    
    if nikkei_data is None:
        try:
            # 日経平均データの読み込み
            nikkei_path = "/content/drive/MyDrive/MDXQ/Nikkei.csv"
            nikkei_df = pd.read_csv(nikkei_path, encoding='utf-8')
            
            print(f"        日経平均データ読み込み: {nikkei_df.shape}")
            print(f"        列名: {list(nikkei_df.columns)}")
            
            # 基準年月形式の統一（既に正しい形式の場合はそのまま使用）
            if '基準年月' in nikkei_df.columns:
                # 既に正しい形式の場合
                print(f"        基準年月形式確認: {nikkei_df['基準年月'].head()}")
            else:
                print("        ⚠️ 基準年月列が見つかりません")
                raise KeyError("基準年月列が存在しません")
            
            # 日次変動率を計算（高値-安値/始値で近似）
            nikkei_df['日次変動率'] = ((nikkei_df['高値'] - nikkei_df['安値']) / nikkei_df['始値'] * 100)
            
            print(f"        日経平均データ: {nikkei_df.shape[0]}件")
            print(f"        期間: {nikkei_df['基準年月'].min()} ～ {nikkei_df['基準年月'].max()}")
            print(f"        利用可能列: 基準年月, 終値, 日次変動率(計算済み)")
            
        except Exception as e:
            print(f"        ⚠️ 日経平均データが見つかりません: {e}")
            print("        → 市場環境特徴量をスキップします")
            nikkei_df = None
    else:
        nikkei_df = nikkei_data
    
    # データフレームのコピー作成
    enhanced_df = df.copy()
    
    # 2. 市場環境との相対比較特徴量
    if nikkei_df is not None:
        print("    🌐 市場環境相対特徴量の作成...")
        
        # 日経平均の月次騰落率計算
        nikkei_df = nikkei_df.sort_values('基準年月')
        nikkei_df['日経_前月終値'] = nikkei_df['終値'].shift(1)
        nikkei_df['日経_月次騰落率'] = ((nikkei_df['終値'] - nikkei_df['日経_前月終値']) / nikkei_df['日経_前月終値'] * 100)
        
        # データ統合
        enhanced_df = enhanced_df.merge(
            nikkei_df[['基準年月', '終値', '日経_月次騰落率', '日次変動率']],
            on='基準年月', how='left', suffixes=('', '_日経')
        )
        
        # 市場相対特徴量の作成
        print("        🎯 市場相対パフォーマンス特徴量...")
        
        # 顧客損益率 vs 日経騰落率
        enhanced_df['損益率_対_日経騰落率'] = enhanced_df['損益率'] - enhanced_df['日経_月次騰落率'].fillna(0)
        
        # 市場環境カテゴリ
        enhanced_df['市場環境'] = pd.cut(
            enhanced_df['日経_月次騰落率'].fillna(0),
            bins=[-float('inf'), -5, -2, 2, 5, float('inf')],
            labels=['大幅下落', '下落', '横ばい', '上昇', '大幅上昇']
        ).astype(str)
        
        # 市場環境別の相対パフォーマンス
        enhanced_df['市場逆張り指標'] = np.where(
            (enhanced_df['損益率'] > 0) & (enhanced_df['日経_月次騰落率'] < 0), 1,  # 市場下落時の利益
            np.where(
                (enhanced_df['損益率'] < 0) & (enhanced_df['日経_月次騰落率'] > 0), -1,  # 市場上昇時の損失
                0  # その他
            )
        )
        
        # ボラティリティ相対評価（簡易版）
        enhanced_df['顧客_月次変動率'] = abs(enhanced_df['損益率'])
        enhanced_df['市場_月次変動率'] = abs(enhanced_df['日経_月次騰落率'].fillna(enhanced_df['顧客_月次変動率'].mean()))
        enhanced_df['変動率_対_市場比'] = enhanced_df['顧客_月次変動率'] / (enhanced_df['市場_月次変動率'] + 0.01)
        
        print(f"        ✅ 市場環境特徴量: 6個作成")
    
    # 3. 顧客セグメント内での相対比較特徴量
    print("    👥 顧客セグメント相対特徴量の作成...")
    
    # 投資方針別のグループ統計
    print("        🎯 投資方針別相対パフォーマンス...")
    for metric in ['損益率', '時価価額', '取得価額']:
        if metric in enhanced_df.columns:
            # 投資方針別の統計
            group_stats = enhanced_df.groupby(['基準年月', '投資方針'])[metric].agg(['mean', 'std']).reset_index()
            group_stats.columns = ['基準年月', '投資方針', f'{metric}_方針別平均', f'{metric}_方針別標準偏差']
            
            # データ統合
            enhanced_df = enhanced_df.merge(group_stats, on=['基準年月', '投資方針'], how='left')
            
            # 相対評価特徴量
            enhanced_df[f'{metric}_方針内偏差'] = (
                enhanced_df[metric] - enhanced_df[f'{metric}_方針別平均']
            ) / (enhanced_df[f'{metric}_方針別標準偏差'] + 0.01)
            
            # 上位パフォーマーフラグ
            enhanced_df[f'{metric}_方針内上位フラグ'] = (
                enhanced_df[f'{metric}_方針内偏差'] > 1.0
            ).astype(int)
    
    # 住所コード別（地域別）相対比較
    print("        🏠 地域別相対パフォーマンス...")
    for metric in ['損益率', '投資規模_合成']:
        if metric in enhanced_df.columns:
            # 地域別統計
            region_stats = enhanced_df.groupby(['基準年月', '住所コード'])[metric].agg(['mean', 'median']).reset_index()
            region_stats.columns = ['基準年月', '住所コード', f'{metric}_地域平均', f'{metric}_地域中央値']
            
            # データ統合
            enhanced_df = enhanced_df.merge(region_stats, on=['基準年月', '住所コード'], how='left')
            
            # 地域内順位（簡易版）
            enhanced_df[f'{metric}_地域内相対位置'] = (
                enhanced_df[metric] - enhanced_df[f'{metric}_地域平均']
            ) / (enhanced_df[f'{metric}_地域平均'].abs() + 0.01)
    
    # 4. 資産規模別相対比較
    print("        💰 資産規模別相対パフォーマンス...")
    
    # 資産規模カテゴリの作成
    enhanced_df['資産規模_5分類'] = pd.qcut(
        enhanced_df['時価価額'], q=5, labels=['最小', '小', '中', '大', '最大'], duplicates='drop'
    ).astype(str)
    
    # 資産規模別統計
    for metric in ['損益率', '前回からの経過月数']:
        if metric in enhanced_df.columns:
            size_stats = enhanced_df.groupby(['基準年月', '資産規模_5分類'])[metric].agg(['mean', 'std']).reset_index()
            size_stats.columns = ['基準年月', '資産規模_5分類', f'{metric}_規模別平均', f'{metric}_規模別標準偏差']
            
            enhanced_df = enhanced_df.merge(size_stats, on=['基準年月', '資産規模_5分類'], how='left')
            
            enhanced_df[f'{metric}_規模内偏差'] = (
                enhanced_df[metric] - enhanced_df[f'{metric}_規模別平均']
            ) / (enhanced_df[f'{metric}_規模別標準偏差'] + 0.01)
    
    # 5. 文脈統合特徴量
    print("        🔗 文脈統合特徴量の作成...")
    
    # 総合相対パフォーマンススコア
    relative_features = [col for col in enhanced_df.columns if '相対' in col or '内偏差' in col or '内上位' in col]
    if len(relative_features) > 0:
        enhanced_df['総合相対パフォーマンス'] = enhanced_df[relative_features].select_dtypes(include=[np.number]).mean(axis=1)
    
    # 文脈的異常度（複数指標で突出している顧客を特定）
    if '損益率_方針内偏差' in enhanced_df.columns and '損益率_規模内偏差' in enhanced_df.columns:
        enhanced_df['多次元突出度'] = np.sqrt(
            enhanced_df['損益率_方針内偏差']**2 + enhanced_df['損益率_規模内偏差']**2
        )
        
        # 突出度フラグ
        enhanced_df['多次元突出フラグ'] = (enhanced_df['多次元突出度'] > 1.5).astype(int)
    
    # 市場環境×個人パフォーマンスの交互作用
    if '損益率_対_日経騰落率' in enhanced_df.columns:
        enhanced_df['市場逆張り×方針内偏差'] = (
            enhanced_df['損益率_対_日経騰落率'] * enhanced_df.get('損益率_方針内偏差', 0)
        )
    
    # 6. 不要な中間特徴量の削除
    cols_to_drop = [col for col in enhanced_df.columns if '別平均' in col or '別標準偏差' in col or '別中央値' in col]
    enhanced_df = enhanced_df.drop(columns=cols_to_drop)
    
    # 7. 文脈特徴量のサマリー
    new_features = [col for col in enhanced_df.columns if col not in df.columns]
    
    print(f"\n    ✅ 文脈特徴量エンジニアリング完了:")
    print(f"        追加特徴量数: {len(new_features)}個")
    print(f"        合計特徴量数: {enhanced_df.shape[1]}個")
    
    # カテゴリ別特徴量数
    market_features = [f for f in new_features if any(x in f for x in ['日経', '市場', '対_日経'])]
    segment_features = [f for f in new_features if any(x in f for x in ['方針', '地域', '規模'])]
    context_features = [f for f in new_features if any(x in f for x in ['相対', '突出', '逆張り'])]
    
    if market_features:
        print(f"        市場環境特徴量: {len(market_features)}個")
    if segment_features:
        print(f"        セグメント特徴量: {len(segment_features)}個")
    if context_features:
        print(f"        文脈統合特徴量: {len(context_features)}個")
    
    # サンプル特徴量の表示
    print(f"\n    📋 主要追加特徴量:")
    for i, feature in enumerate(new_features[:8]):
        print(f"        {i+1}. {feature}")
    if len(new_features) > 8:
        print(f"        ... 他{len(new_features)-8}個")
    
    return enhanced_df, new_features

# =============================================================================
# 7. 特徴量選択関数（統計的有意性+重要度ベース）
# =============================================================================

def select_optimal_features(statistical_results, importance_scores, feature_names, top_n=30):
    """統計的有意性と重要度に基づく最適特徴量選択"""
    
    print("\n🎯 統計的根拠に基づく特徴量選択開始...")
    
    # 1. 重要度辞書作成
    importance_dict = dict(zip(feature_names, importance_scores))
    
    # 2. 特徴量スコアリング
    feature_scores = []
    
    for _, row in statistical_results.iterrows():
        feature = row['feature']
        
        # 統計的有意性スコア
        is_significant = row.get('t_significant', False) or row.get('u_significant', False)
        effect_size = row['effect_size'] if not pd.isna(row['effect_size']) else 0
        
        # 重要度スコア
        importance = importance_dict.get(feature, 0)
        
        # 統合スコア計算
        stat_score = 0
        if is_significant and effect_size >= 0.3:
            stat_score = 100  # 超高効果量
        elif is_significant and effect_size >= 0.15:
            stat_score = 80   # 高効果量
        elif is_significant and effect_size >= 0.05:
            stat_score = 60   # 中効果量
        elif effect_size >= 0.05:
            stat_score = 40   # 有意でないが効果量あり
        else:
            stat_score = 20   # 低効果
        
        # 重要度スコア（0-100に正規化）
        importance_score = min(importance * 1000, 100)
        
        # 最終統合スコア
        final_score = stat_score * 0.7 + importance_score * 0.3
        
        feature_scores.append({
            'feature': feature,
            'final_score': final_score,
            'statistical_score': stat_score,
            'importance_score': importance_score,
            'effect_size': effect_size,
            'is_significant': is_significant,
            'importance': importance
        })
    
    # 3. スコア順ソート
    feature_scores_df = pd.DataFrame(feature_scores).sort_values('final_score', ascending=False)
    
    # 4. Top特徴量選択
    selected_features = feature_scores_df.head(top_n)['feature'].tolist()
    
    # 5. 結果表示
    print(f"    📊 特徴量選択結果: {len(feature_names)}個 → {len(selected_features)}個")
    print(f"    🔧 削減率: {(1-len(selected_features)/len(feature_names))*100:.1f}%")
    
    print(f"\n    🏆 選択された特徴量 TOP {top_n}:")
    print("    " + "="*120)
    print(f"    {'順位':>4s} | {'特徴量':30s} | {'統合スコア':>8s} | {'統計スコア':>8s} | {'重要度スコア':>10s} | {'効果量':>6s} | {'有意性':>6s}")
    print("    " + "="*120)
    
    for i, (_, row) in enumerate(feature_scores_df.head(20).iterrows()):  # 上位20個表示
        rank = i + 1
        feature = row['feature'][:28]
        final_score = row['final_score']
        stat_score = row['statistical_score']
        imp_score = row['importance_score']
        effect_size = row['effect_size']
        significance = "★★★" if row['is_significant'] else "－"
        
        print(f"    {rank:4d} | {feature:30s} | {final_score:8.1f} | {stat_score:8.1f} | {imp_score:10.1f} | {effect_size:6.3f} | {significance:>6s}")
    
    # 6. カテゴリ別選択状況
    selected_categories = {
        '基本特徴量': [f for f in selected_features if any(x in f for x in ['時価価額_処理済み', '取得価額_処理済み', '評価損益_処理済み', '損益率'])],
        'ラグ特徴量': [f for f in selected_features if '1ヶ月前' in f or '2ヶ月前' in f],
        '移動統計': [f for f in selected_features if '移動' in f],
        '交互作用': [f for f in selected_features if '×' in f],
        '投資活動': [f for f in selected_features if '投資活動' in f or '投資有無' in f],
        'カテゴリ': [f for f in selected_features if 'カテゴリ' in f or '対数' in f]
    }
    
    print(f"\n    📋 カテゴリ別選択状況:")
    for category, features in selected_categories.items():
        if features:
            print(f"        {category}: {len(features)}個")
    
    # 7. 除外された重要特徴量の警告
    excluded_important = feature_scores_df[
        (feature_scores_df['importance'] > 0.01) & 
        (~feature_scores_df['feature'].isin(selected_features))
    ].head(5)
    
    if len(excluded_important) > 0:
        print(f"\n    ⚠️ 除外された重要特徴量（重要度>0.01）:")
        for _, row in excluded_important.iterrows():
            print(f"        {row['feature']} (重要度: {row['importance']:.4f}, 効果量: {row['effect_size']:.3f})")
    
    return selected_features, feature_scores_df

# =============================================================================
# 7. 期間別分析関数
# =============================================================================

def analyze_single_period(X_train, y_train, X_val, y_val, feature_names, period_num):
    """単一期間での統計的ベースライン分析"""
    
    print(f"\n🔧 期間{period_num} データクリーニング...")
    
    # データクリーニング
    X_train_clean, X_val_clean = clean_data(X_train, X_val)
    
    print(f"    ✅ クリーニング完了: 学習{X_train_clean.shape}, 検証{X_val_clean.shape}")
    
    # 1. 純粋RandomForest学習
    print(f"\n🌲 期間{period_num} - 純粋RandomForest分析...")
    model, metrics = train_pure_randomforest(X_train_clean, y_train, X_val_clean, y_val, feature_names)
    
    # 2. 特徴量重要度分析
    print(f"\n📊 期間{period_num} - 特徴量重要度分析...")
    importance_analysis = analyze_feature_importance(
        model, feature_names, X_val_clean, y_val, metrics['predictions']
    )
    
    # 3. 統計的有意性検定
    print(f"\n🔬 期間{period_num} - 統計的有意性検定...")
    statistical_tests = perform_statistical_tests(
        X_val_clean, y_val, metrics['predictions'], feature_names
    )
    
    # 4. 特徴量選択
    print(f"\n🎯 期間{period_num} - 統計的根拠による特徴量選択...")
    selected_features, feature_scores_df = select_optimal_features(
        statistical_tests, model.feature_importances_, feature_names, top_n=35
    )
    
    # 5. 選択された特徴量での再学習
    print(f"\n🚀 期間{period_num} - 選択特徴量でのモデル再学習...")
    X_train_selected = X_train_clean[selected_features].copy()
    X_val_selected = X_val_clean[selected_features].copy()
    
    selected_model, selected_metrics = train_pure_randomforest(
        X_train_selected, y_train, X_val_selected, y_val, selected_features
    )
    
    # 6. 統計的重み調整
    print(f"\n🔧 期間{period_num} - 統計的重み調整...")
    feature_weights = apply_statistical_weights(statistical_tests, selected_features)
    
    weighted_model, weighted_metrics = train_weighted_randomforest(
        X_train_selected, y_train, X_val_selected, y_val, feature_weights
    )
    
    # 7. 期間別結果サマリー
    print(f"\n📈 期間{period_num} - 性能比較:")
    print(f"    ベースライン AUC: {metrics['auc']:.4f}, F1: {metrics['f1_score']:.4f}")
    print(f"    特徴量選択 AUC: {selected_metrics['auc']:.4f}, F1: {selected_metrics['f1_score']:.4f}")
    print(f"    重み調整  AUC: {weighted_metrics['auc']:.4f}, F1: {weighted_metrics['f1_score']:.4f}")
    
    auc_improvement = weighted_metrics['auc'] - metrics['auc']
    f1_improvement = weighted_metrics['f1_score'] - metrics['f1_score']
    print(f"    総改善    AUC: {auc_improvement:+.4f}, F1: {f1_improvement:+.4f}")
    
    return {
        'period': period_num,
        'baseline_model': model,
        'selected_model': selected_model,
        'weighted_model': weighted_model,
        'baseline_metrics': metrics,
        'selected_metrics': selected_metrics,
        'weighted_metrics': weighted_metrics,
        'original_features': feature_names,
        'selected_features': selected_features,
        'feature_weights': feature_weights,
        'feature_scores': feature_scores_df,
        'importance_analysis': importance_analysis,
        'statistical_tests': statistical_tests,
        'auc_improvement': auc_improvement,
        'f1_improvement': f1_improvement
    }

def clean_data(X_train, X_val):
    """データクリーニング関数"""
    
    # データのコピー作成
    X_train_clean = X_train.copy()
    X_val_clean = X_val.copy()
    
    # カテゴリカル変数の処理
    categorical_columns = X_train_clean.select_dtypes(include=['object']).columns
    label_encoders = {}
    
    print(f"    🔤 カテゴリカル変数の処理: {list(categorical_columns)}")
    
    for col in categorical_columns:
        le = LabelEncoder()
        
        # 学習データとテストデータを結合してfitし、一貫したエンコーディングを確保
        combined_values = pd.concat([X_train_clean[col].astype(str), X_val_clean[col].astype(str)])
        le.fit(combined_values)
        
        X_train_clean[col] = le.transform(X_train_clean[col].astype(str))
        X_val_clean[col] = le.transform(X_val_clean[col].astype(str))
        
        label_encoders[col] = le
    
    # 数値列のNaN/Inf処理
    numeric_columns = X_train_clean.select_dtypes(include=[np.number]).columns
    print(f"    🔢 数値変数のクリーニング: {len(numeric_columns)}列")
    
    for col in numeric_columns:
        # NaN/Inf値をチェック
        nan_count_train = X_train_clean[col].isna().sum()
        inf_count_train = np.isinf(X_train_clean[col]).sum()
        
        if nan_count_train > 0 or inf_count_train > 0:
            print(f"        {col}: NaN={nan_count_train}, Inf={inf_count_train}")
        
        X_train_clean[col] = X_train_clean[col].replace([np.inf, -np.inf], np.nan).fillna(0)
        X_val_clean[col] = X_val_clean[col].replace([np.inf, -np.inf], np.nan).fillna(0)
    
    return X_train_clean, X_val_clean

# =============================================================================
# 8. 統計的重み調整関数
# =============================================================================

def apply_statistical_weights(test_df, feature_names):
    """統計的有意性に基づく特徴量重み調整"""
    
    print("\n🔧 統計的重み調整開始...")
    
    # 1. 効果量ベースの重み設定
    weights = {}
    high_effect_features = []
    medium_effect_features = []
    low_effect_features = []
    fp_reduction_features = []
    
    for _, row in test_df.iterrows():
        feature = row['feature']
        effect_size = row['effect_size'] if not pd.isna(row['effect_size']) else 0
        is_significant = row.get('t_significant', False) or row.get('u_significant', False)
        
        # 効果量によるカテゴリ分類
        if effect_size >= 0.3 and is_significant:
            weights[feature] = 1.5  # +50%
            high_effect_features.append(feature)
        elif effect_size >= 0.15 and is_significant:
            weights[feature] = 1.25  # +25%
            medium_effect_features.append(feature)
        elif effect_size >= 0.05 and is_significant:
            weights[feature] = 1.1   # +10%
            low_effect_features.append(feature)
        else:
            weights[feature] = 1.0   # デフォルト
    
    # 2. FP削減特化重み（誤分類分析から）
    fp_specific_features = [
        '時価価額×履歴', '投資頻度×パフォーマンス', '経験×最近パフォーマンス',
        '累積平均損益率', '時価価額_移動平均_6ヶ月'
    ]
    
    for feature in fp_specific_features:
        if feature in weights:
            weights[feature] *= 0.9  # -10% (FP削減)
            fp_reduction_features.append(feature)
    
    # 3. 重み調整結果の表示
    print("    📊 重み調整結果:")
    print(f"        高効果量特徴量 (+50%): {len(high_effect_features)}個")
    for f in high_effect_features[:5]:  # 上位5つ表示
        print(f"            {f}: {weights[f]:.2f}")
    
    print(f"        中効果量特徴量 (+25%): {len(medium_effect_features)}個")
    for f in medium_effect_features[:3]:  # 上位3つ表示
        print(f"            {f}: {weights[f]:.2f}")
    
    print(f"        FP削減特徴量 (-10%): {len(fp_reduction_features)}個")
    for f in fp_reduction_features:
        print(f"            {f}: {weights[f]:.2f}")
    
    # 4. RandomForestでの重み実装準備
    # sample_weightを計算
    print("    🎯 RandomForest重み調整準備完了")
    
    return weights

def train_weighted_randomforest(X_train, y_train, X_val, y_val, feature_weights):
    """軽量化された統計的重み調整RandomForest学習"""
    
    print("\n🌲 軽量化重み調整RandomForest分析...")
    
    # 1. 重み調整された学習データ作成（sample_weight使用）
    from sklearn.ensemble import RandomForestClassifier
    
    # 各サンプルの統計的重要度を計算
    print("    ⚡ 高速重み計算中...")
    
    # 特徴量重要度ベースの簡易重み計算
    high_weight_features = [f for f, w in feature_weights.items() if w >= 1.3]
    medium_weight_features = [f for f, w in feature_weights.items() if 1.1 <= w < 1.3]
    
    print(f"        高重要特徴量: {len(high_weight_features)}個")
    print(f"        中重要特徴量: {len(medium_weight_features)}個")
    
    # サンプル重みの簡易計算
    sample_weights = np.ones(len(X_train))
    
    # 高重要特徴量を多く持つサンプルに重み付け
    for feature in high_weight_features:
        if feature in X_train.columns:
            # 特徴量値の上位30%に重み1.2適用
            threshold = np.percentile(X_train[feature], 70)
            sample_weights[X_train[feature] > threshold] *= 1.2
    
    print(f"        サンプル重み: 平均={sample_weights.mean():.3f}, 範囲=[{sample_weights.min():.3f}, {sample_weights.max():.3f}]")
    
    # 2. 重み付き学習
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight=None,
        n_jobs=-1
    )
    
    print("    📊 学習データ分布確認:")
    print(f"        学習データ: 0={sum(y_train==0)}件, 1={sum(y_train==1)}件")
    print(f"        検証データ: 0={sum(y_val==0)}件, 1={sum(y_val==1)}件")
    print(f"        正例比率: 学習={y_train.mean():.3f}, 検証={y_val.mean():.3f}")
    
    # 重み付き学習実行
    print("    🔄 重み付きモデル学習中...")
    model.fit(X_train, y_train, sample_weight=sample_weights)
    
    # 3. 予測実行（シンプル）
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    
    print("    ✅ 高速重み調整完了")
    
    # 4. 高速閾値探索
    print("    🔍 高速閾値探索...")
    
    from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    
    best_threshold = 0.5
    best_f1 = 0
    
    thresholds = [0.2, 0.3, 0.4, 0.5, 0.6]  # 探索範囲を縮小
    for threshold in thresholds:
        y_pred_thresh = (y_pred_proba >= threshold).astype(int)
        f1 = f1_score(y_val, y_pred_thresh, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    # 最終予測
    y_pred_final = (y_pred_proba >= best_threshold).astype(int)
    
    # 5. 評価指標計算
    cm = confusion_matrix(y_val, y_pred_final)
    accuracy = accuracy_score(y_val, y_pred_final)
    precision = precision_score(y_val, y_pred_final, zero_division=0)
    recall = recall_score(y_val, y_pred_final, zero_division=0)
    f1 = f1_score(y_val, y_pred_final, zero_division=0)
    auc = roc_auc_score(y_val, y_pred_proba)
    
    # 6. 結果表示
    print(f"\n    📊 軽量化重み調整RandomForest結果:")
    print("    ┌─────────────┬─────────────┐")
    print("    │  予測\\実際   │     0      │     1      │")
    print("    ├─────────────┼─────────────┤")
    print(f"    │     0       │{cm[0,0]:11d} │{cm[0,1]:11d} │")
    print(f"    │     1       │{cm[1,0]:11d} │{cm[1,1]:11d} │")
    print("    └─────────────┴─────────────┘")
    print(f"    最適閾値: {best_threshold:.2f}")
    print(f"    Accuracy:  {accuracy:.4f}")
    print(f"    Precision: {precision:.4f}")
    print(f"    Recall:    {recall:.4f}")
    print(f"    F1-Score:  {f1:.4f}")
    print(f"    AUC:       {auc:.4f}")
    
    # 確率分離度計算
    pos_probs = y_pred_proba[y_val == 1]
    neg_probs = y_pred_proba[y_val == 0]
    prob_separation = pos_probs.mean() - neg_probs.mean()
    
    print(f"    🎯 確率分離度: {prob_separation:.4f}")
    print(f"    正例予測確率: 平均={pos_probs.mean():.4f}, 標準偏差={pos_probs.std():.4f}")
    print(f"    負例予測確率: 平均={neg_probs.mean():.4f}, 標準偏差={neg_probs.std():.4f}")
    
    return model, {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc': auc,
        'confusion_matrix': cm,
        'predictions': y_pred_final,
        'probabilities': y_pred_proba,
        'probability_separation': prob_separation,
        'best_threshold': best_threshold
    }

# =============================================================================
# 7. メイン実行関数
# =============================================================================

def main():
    """メイン実行関数（期間1-6すべて対応）"""
    
    print("\n" + "="*60)
    print("🚀 統計的根拠に基づく真のベースライン分析開始（期間1-6）")
    print("="*60)
    
    # 1. データ読み込み
    train_df, test_df = load_and_prepare_data()
    
    if train_df is None:
        print("❌ データ読み込みに失敗しました")
        return
    
    # 2. 基本特徴量エンジニアリング
    train_df, feature_names = create_features(train_df)
    
    print(f"\n📊 基本特徴量エンジニアリング完了:")
    print(f"    学習データ: {train_df.shape}")
    print(f"    基本特徴量数: {len(feature_names)}")
    print(f"    目的変数分布: 0={sum(train_df['y']==0)}件, 1={sum(train_df['y']==1)}件")
    print(f"    正例比率: {train_df['y'].mean():.3f}")
    
    # 3. 文脈特徴量エンジニアリング
    print("\n" + "="*60)
    print("🌟 文脈特徴量エンジニアリング（市場環境・顧客セグメント相対比較）")
    print("="*60)
    
    train_df, contextual_features = create_contextual_features(train_df)
    
    # 特徴量リストの更新（データリーク除去）
    exclude_columns = ['顧客ID', '基準年月', 'y', '基準年月_date'] + [f'train_term_{i}' for i in range(1, 7)]
    
    # 未来情報（データリーク）の除去
    future_leak_columns = [col for col in train_df.columns if any(x in col for x in ['翌月', '翌々月'])]
    if future_leak_columns:
        print(f"\n⚠️ データリーク検出・除去:")
        for col in future_leak_columns:
            print(f"        除去: {col}")
        exclude_columns.extend(future_leak_columns)
    
    feature_names = [col for col in train_df.columns if col not in exclude_columns]
    
    print(f"\n📊 文脈特徴量エンジニアリング完了:")
    print(f"    最終学習データ: {train_df.shape}")
    print(f"    最終特徴量数: {len(feature_names)} (追加: {len(contextual_features)})")
    print(f"    目的変数分布: 0={sum(train_df['y']==0)}件, 1={sum(train_df['y']==1)}件")
    print(f"    正例比率: {train_df['y'].mean():.3f}")
    
    # 4. 期間別学習データの確認とデータ分割
    print("\n📅 期間別学習データの確認...")
    
    train_df['基準年月_date'] = pd.to_datetime(train_df['基準年月'], format='%Y-%m')
    
    # train_term_X列の確認
    train_term_columns = [col for col in train_df.columns if col.startswith('train_term_')]
    
    # 全期間の結果を格納する辞書
    all_periods_results = {}
    
    if len(train_term_columns) > 0:
        print(f"    📋 検出された期間列: {train_term_columns}")
        
        # 各期間のデータ件数確認
        print(f"    📊 各予測期間のデータ件数:")
        for i in range(1, 7):
            term_col = f'train_term_{i}'
            if term_col in train_df.columns:
                term_count = train_df[train_df[term_col] == 1].shape[0]
                term_positive = train_df[train_df[term_col] == 1]['y'].sum() if term_count > 0 else 0
                term_rate = term_positive/term_count*100 if term_count > 0 else 0
                print(f"        期間{i}: {term_count}件 (正例: {term_positive}件, {term_rate:.1f}%)")
        
        # 期間1-6すべてで統計的ベースライン分析
        print(f"\n🎯 期間1-6すべてで統計的ベースライン分析実行")
        
        for target_period in range(1, 7):
            print(f"\n" + "="*50)
            print(f"📊 期間{target_period}の統計的ベースライン分析")
            print("="*50)
            
            term_col = f'train_term_{target_period}'
            if term_col not in train_df.columns:
                print(f"    ⚠️ {term_col}が見つかりません。スキップします。")
                continue
            
            # 期間データを抽出
            period_data = train_df[train_df[term_col] == 1].copy()
            
            if len(period_data) == 0:
                print(f"    ⚠️ 期間{target_period}にデータがありません。スキップします。")
                continue
            
            print(f"    期間{target_period}データ: {len(period_data)}件")
            print(f"    正例比率: {period_data['y'].mean():.3f} ({period_data['y'].sum()}件/{len(period_data)}件)")
            
            # 基準年月でソート
            period_data = period_data.sort_values('基準年月_date')
            
            # 8:2の時系列分割（データリーク防止）
            print(f"    📊 時系列8:2分割（学習:検証）:")
            split_point = int(len(period_data) * 0.8)
            
            if split_point < 100:  # 最小学習データサイズチェック
                print(f"    ⚠️ 学習データが少なすぎます({split_point}件)。スキップします。")
                continue
            
            train_data = period_data.iloc[:split_point]
            val_data = period_data.iloc[split_point:]
            
            print(f"        学習データ: {len(train_data)}件 (正例: {train_data['y'].sum()}件, {train_data['y'].mean():.3f})")
            print(f"        検証データ: {len(val_data)}件 (正例: {val_data['y'].sum()}件, {val_data['y'].mean():.3f})")
            
            # 特徴量とターゲットの分離
            X_train = train_data[feature_names].copy()
            y_train = train_data['y'].copy()
            X_val = val_data[feature_names].copy()
            y_val = val_data['y'].copy()
            
            print(f"        学習期間: {train_data['基準年月'].min()} ～ {train_data['基準年月'].max()}")
            print(f"        検証期間: {val_data['基準年月'].min()} ～ {val_data['基準年月'].max()}")
            
            # 期間別分析実行
            period_results = analyze_single_period(
                X_train, y_train, X_val, y_val, feature_names, target_period
            )
            
            all_periods_results[target_period] = period_results
        
    else:
        # フォールバック: 期間1のみ日付ベース分割
        print(f"    ⚠️ train_term_列が見つかりません。期間1として日付ベース分割を使用")
        
        target_period = 1
        
        # 2021年までを学習、2022年1-2月を検証
        train_mask = train_df['基準年月_date'] < '2022-01-01'
        val_mask = (train_df['基準年月_date'] >= '2022-01-01') & (train_df['基準年月_date'] < '2022-03-01')
        
        X_train = train_df[train_mask][feature_names].copy()
        y_train = train_df[train_mask]['y'].copy()
        X_val = train_df[val_mask][feature_names].copy()
        y_val = train_df[val_mask]['y'].copy()
        
        print(f"        学習データ: {len(X_train)}件 (正例: {sum(y_train)}件)")
        print(f"        検証データ: {len(X_val)}件 (正例: {sum(y_val)}件)")
        print(f"        学習期間: ～2021年12月")
        print(f"        検証期間: 2022年1-2月")
        
        # 単一期間分析実行
        period_results = analyze_single_period(
            X_train, y_train, X_val, y_val, feature_names, target_period
        )
        
        all_periods_results[target_period] = period_results
    
    # 全期間の結果分析とまとめ
    print("\n" + "="*80)
    print("📊 全期間統計的ベースライン分析結果まとめ")
    print("="*80)
    
    if len(all_periods_results) == 0:
        print("❌ 分析可能な期間がありませんでした")
        return None
    
    # 1. 期間別性能サマリー
    print(f"\n📈 期間別性能サマリー:")
    print(f"    {'期間':>4s} | {'ベースライン AUC':>12s} | {'重み調整 AUC':>12s} | {'AUC改善':>8s} | {'F1改善':>8s} | {'データ数':>8s}")
    print(f"    {'-'*4} | {'-'*12} | {'-'*12} | {'-'*8} | {'-'*8} | {'-'*8}")
    
    total_auc_improvement = 0
    total_f1_improvement = 0
    successful_periods = 0
    
    for period, results in all_periods_results.items():
        baseline_auc = results['baseline_metrics']['auc']
        weighted_auc = results['weighted_metrics']['auc']
        auc_improvement = results['auc_improvement']
        f1_improvement = results['f1_improvement']
        
        # データ数を取得（近似）
        data_count = len(results['baseline_metrics']['predictions'])
        
        print(f"    {period:4d} | {baseline_auc:12.4f} | {weighted_auc:12.4f} | {auc_improvement:+8.4f} | {f1_improvement:+8.4f} | {data_count:8d}")
        
        total_auc_improvement += auc_improvement
        total_f1_improvement += f1_improvement
        successful_periods += 1
    
    # 2. 全期間平均性能
    avg_auc_improvement = total_auc_improvement / successful_periods if successful_periods > 0 else 0
    avg_f1_improvement = total_f1_improvement / successful_periods if successful_periods > 0 else 0
    
    print(f"\n📊 全期間平均改善:")
    print(f"    成功期間数: {successful_periods}/6")
    print(f"    平均AUC改善: {avg_auc_improvement:+.4f}")
    print(f"    平均F1改善: {avg_f1_improvement:+.4f}")
    
    # 3. 最優秀期間の特定
    if successful_periods > 0:
        best_period = max(all_periods_results.keys(), 
                         key=lambda p: all_periods_results[p]['auc_improvement'])
        best_results = all_periods_results[best_period]
        
        print(f"\n🏆 最優秀期間: 期間{best_period}")
        print(f"    AUC改善: {best_results['auc_improvement']:+.4f}")
        print(f"    F1改善: {best_results['f1_improvement']:+.4f}")
        print(f"    最終AUC: {best_results['weighted_metrics']['auc']:.4f}")
        print(f"    最終F1: {best_results['weighted_metrics']['f1_score']:.4f}")
        
        # 最優秀期間の特徴量TOP5表示
        best_features = best_results['selected_features'][:5]
        print(f"    主要特徴量: {', '.join(best_features)}")
    
    # 4. 共通重要特徴量の分析
    print(f"\n🔍 共通重要特徴量分析:")
    
    # 各期間で選択された特徴量を集計
    feature_frequency = {}
    for period, results in all_periods_results.items():
        for feature in results['selected_features']:
            feature_frequency[feature] = feature_frequency.get(feature, 0) + 1
    
    # 複数期間で選択された特徴量
    common_features = {feature: freq for feature, freq in feature_frequency.items() 
                      if freq >= min(2, successful_periods)}
    
    if common_features:
        sorted_common = sorted(common_features.items(), key=lambda x: x[1], reverse=True)
        print(f"    複数期間共通特徴量 (TOP 10):")
        for i, (feature, freq) in enumerate(sorted_common[:10]):
            print(f"        {i+1:2d}. {feature:30s}: {freq}/{successful_periods}期間")
    else:
        print(f"    複数期間共通特徴量: なし（期間固有の特徴量が重要）")
    
    # 5. 全体的評価と推奨事項
    print(f"\n🎯 全体評価:")
    
    if avg_auc_improvement >= 0.05:
        overall_grade = "優秀"
        recommendation = "recommend_gbm"
        print(f"    評価: {overall_grade} (平均AUC改善 {avg_auc_improvement:+.4f})")
        print(f"    💡 GBMモデル(LightGBM/XGBoost)での更なる改善を強く推奨")
        print(f"    🚀 期間別最適パラメータの統合戦略が有効")
    elif avg_auc_improvement >= 0.02:
        overall_grade = "良好"
        recommendation = "consider_gbm"
        print(f"    評価: {overall_grade} (平均AUC改善 {avg_auc_improvement:+.4f})")
        print(f"    📝 GBMモデルでの改善検討を推奨")
        print(f"    🔧 期間別特性を活かした最適化が必要")
    elif avg_auc_improvement >= 0.00:
        overall_grade = "標準"
        recommendation = "need_more_work"
        print(f"    評価: {overall_grade} (平均AUC改善 {avg_auc_improvement:+.4f})")
        print(f"    ⚠️ 限定的改善。追加的特徴量エンジニアリングが必要")
        print(f"    🔬 より高度な手法の検討が必要")
    else:
        overall_grade = "要改善"
        recommendation = "reconsider_approach"
        print(f"    評価: {overall_grade} (平均AUC改善 {avg_auc_improvement:+.4f})")
        print(f"    🚫 現在のアプローチでは改善困難")
        print(f"    🔄 根本的なアプローチ見直しが必要")
    
    # 6. 次期実装推奨事項
    print(f"\n📋 次期実装推奨事項:")
    
    if recommendation == "recommend_gbm":
        print(f"    1. 🚀 04_gbm_baseline_models.py: 全期間でLightGBM/XGBoost比較")
        print(f"    2. 🎯 05_optuna_hyperparameter_tuning.py: 期間別最適化")
        print(f"    3. 📊 期間統合アンサンブルモデル構築")
        print(f"    4. 💼 ビジネス価値最大化チューニング")
    elif recommendation == "consider_gbm":
        print(f"    1. 📝 04_gbm_baseline_models.py: 最優秀期間でのGBM試行")
        print(f"    2. 🔍 特徴量エンジニアリング強化")
        print(f"    3. 🎯 改善確認後、全期間展開検討")
    elif recommendation == "need_more_work":
        print(f"    1. 🔬 追加特徴量エンジニアリング")
        print(f"    2. 📈 データ品質向上（外れ値処理等）")
        print(f"    3. 🎯 期間別特性分析の深化")
        print(f"    4. 🚀 改善後、GBMモデル試行")
    else:
        print(f"    1. 🔄 根本的アプローチ見直し")
        print(f"    2. 📊 問題設定・目的変数の再検討")
        print(f"    3. 🔍 データ理解の深化")
        print(f"    4. 💡 外部データ統合検討")
    
    print(f"\n✅ 全期間統計的ベースライン分析完了！")
    print(f"📈 成功期間: {successful_periods}/6")
    print(f"🎯 推奨次ステップ: {recommendation}")
    
    return {
        'all_periods_results': all_periods_results,
        'successful_periods': successful_periods,
        'avg_auc_improvement': avg_auc_improvement,
        'avg_f1_improvement': avg_f1_improvement,
        'best_period': best_period if successful_periods > 0 else None,
        'best_results': best_results if successful_periods > 0 else None,
        'common_features': common_features,
        'overall_grade': overall_grade,
        'recommendation': recommendation,
        'feature_names': feature_names
    }

# =============================================================================
# 9. 実行
# =============================================================================

if __name__ == "__main__":
    # メモリ最適化
    gc.collect()
    
    # メイン実行
    results = main()
    
    # メモリクリーンアップ
    gc.collect()
    
    print(f"\n🎉 処理完了！メモリ使用量を最適化しました。")