# -*- coding: utf-8 -*-
"""
03_時系列予測モデル構築（修正版）
テーマ3_"売れる相手"は誰だ？ - 金融業のAIマーケティング体験

目的:
- 各予測期間での適切な時系列分割
- データリークを防いだ学習・検証
- 各期間での精度評価
- test.csvの6,000件に対する最終予測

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

# 機械学習ライブラリ
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import lightgbm as lgb
import xgboost as xgb

# クラス不均衡対策ライブラリ
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN  # SMOTEとアンダーサンプリングの組み合わせ

# 日本語表示設定
try:
    import japanize_matplotlib
    print("日本語表示設定を適用しました")
except ImportError:
    print("japanize_matplotlibが利用できません。英語表示で実行します")

# 警告の非表示
import warnings
warnings.filterwarnings('ignore')

# 乱数シード設定（再現性の確保）
np.random.seed(42)
print("環境設定完了")

# =============================================================================
# 2. データ読み込み・基本確認
# =============================================================================

print("=== データ読み込み開始 ===")

# 基本設定
base_dir = '/content/drive/MyDrive/MDXQ/'

# データ読み込み
train_df = pd.read_csv(base_dir + 'train.csv')
test_df = pd.read_csv(base_dir + 'test.csv')

print(f"元の学習データ: {train_df.shape}")
print(f"元のテストデータ: {test_df.shape}")

# 約定データ一覧表の読み込みと対面取引の抽出
try:
    transaction_df = pd.read_csv(base_dir + '約定データ一覧表.csv')
    print(f"約定データ総件数: {transaction_df.shape}")
    
    # 対面取引のみを抽出（オンライン取引と積立投信を除外）
    face_to_face_transactions = transaction_df[
        (transaction_df['オンライン取引フラグ'] == 0) &  # オンライン取引を除外
        (transaction_df['積立投資購入の新規/既存'] != 'existing') &  # 既存積立投資を除外
        (transaction_df['取引コード'] != 2)  # 積立投資による購入を除外
    ]
    
    print(f"対面取引件数: {len(face_to_face_transactions)}件")
    print(f"除外された取引件数: {len(transaction_df) - len(face_to_face_transactions)}件")
    
    # 対面取引を行った顧客IDを抽出
    face_to_face_customers = face_to_face_transactions['顧客ID'].unique()
    print(f"対面取引顧客数: {len(face_to_face_customers)}件")
    
    # train_dfとtest_dfを対面取引顧客のみに絞り込み
    train_df_original = train_df.copy()
    test_df_original = test_df.copy()
    
    train_df = train_df[train_df['顧客ID'].isin(face_to_face_customers)]
    test_df = test_df[test_df['顧客ID'].isin(face_to_face_customers)]
    
    print(f"フィルタリング後の学習データ: {train_df.shape}")
    print(f"フィルタリング後のテストデータ: {test_df.shape}")
    print(f"除外された学習データ件数: {len(train_df_original) - len(train_df)}件")
    print(f"除外されたテストデータ件数: {len(test_df_original) - len(test_df)}件")
    
except FileNotFoundError:
    print("約定データ一覧表が見つかりません。基本データのみで処理を続行します。")

# 各予測期間のデータ件数確認
print("\n📈 各予測期間のデータ件数（対面取引のみ）:")
for i in range(1, 7):
    train_count = train_df[train_df[f'train_term_{i}'] == 1].shape[0]
    test_count = test_df[test_df[f'test_term_{i}'] == 1].shape[0]
    print(f"期間{i}: 学習データ {train_count}件, テストデータ {test_count}件")

# =============================================================================
# 3. 特徴量エンジニアリング関数
# =============================================================================

def create_features(df):
    """特徴量エンジニアリング（外れ値・欠損値処理付き）"""
    df = df.copy()
    
    # 1. 外れ値処理（より緩やかな設定）
    def handle_outliers(series, name):
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 2.0 * IQR  # 1.5 → 2.0に緩和
        upper_bound = Q3 + 2.0 * IQR  # 1.5 → 2.0に緩和
        
        # 外れ値フラグの作成
        df[f'{name}_外れ値フラグ'] = ((series < lower_bound) | (series > upper_bound)).astype(int)
        
        # 外れ値のクリッピング（より緩やか）
        series_clipped = np.clip(series, lower_bound, upper_bound)
        
        print(f"    {name}: 外れ値 {sum(df[f'{name}_外れ値フラグ'])}件 ({sum(df[f'{name}_外れ値フラグ'])/len(df)*100:.1f}%)")
        
        return series_clipped
    
    # 数値変数の外れ値処理
    df['取得価額_処理済み'] = handle_outliers(df['取得価額'], '取得価額')
    df['時価価額_処理済み'] = handle_outliers(df['時価価額'], '時価価額')
    df['評価損益_処理済み'] = handle_outliers(df['評価損益'], '評価損益')
    
    # 2. 欠損値処理
    # 損益率の計算（0除算対策）
    df['損益率'] = df['評価損益'] / df['取得価額']
    df['損益率'] = df['損益率'].replace([np.inf, -np.inf], np.nan)
    df['損益率'] = df['損益率'].fillna(0)  # 投資なし顧客は0%の損益率
    
    # 投資有無フラグの作成
    df['投資有無'] = (df['取得価額'] > 0).astype(int)
    
    # 3. 多重共線性対策
    # 取得価額と時価価額の合成特徴量（相関0.984対策）
    df['投資規模_合成'] = (df['取得価額_処理済み'] + df['時価価額_処理済み']) / 2
    df['投資効率_比率'] = df['時価価額_処理済み'] / df['取得価額_処理済み']
    df['投資効率_比率'] = df['投資効率_比率'].replace([np.inf, -np.inf], 1.0).fillna(1.0)
    
    # 4. 対数変換（右裾分布の正規化）
    df['取得価額_対数'] = np.log1p(df['取得価額_処理済み'])
    df['時価価額_対数'] = np.log1p(df['時価価額_処理済み'])
    df['評価損益_対数'] = np.log1p(df['評価損益_処理済み'].abs()) * np.sign(df['評価損益_処理済み'])
    
    # 5. 基準年月から年・月を抽出
    df['基準年月'] = pd.to_datetime(df['基準年月'])
    df['year'] = df['基準年月'].dt.year
    df['month'] = df['基準年月'].dt.month
    
    # 6. カテゴリ変数の処理
    df['住所コード'] = df['住所コード'].astype('category').cat.codes
    df['投資方針'] = df['投資方針'].astype('category').cat.codes
    
    # 7. 投資規模のカテゴリ化
    df['投資規模_カテゴリ'] = pd.cut(df['取得価額_処理済み'], 
                                   bins=[0, 100, 500, 1000, float('inf')],
                                   labels=[0, 1, 2, 3])
    df['投資規模_カテゴリ'] = df['投資規模_カテゴリ'].fillna(0).astype(int)
    
    # 8. 損益率のカテゴリ化
    df['損益率_カテゴリ'] = pd.cut(df['損益率'], 
                                 bins=[-1, 0, 0.05, 0.1, 0.2, float('inf')],
                                 labels=[0, 1, 2, 3, 4])
    df['損益率_カテゴリ'] = df['損益率_カテゴリ'].fillna(0).astype(int)
    
    # 9. 新しい特徴量の追加（誤分類分析結果に基づく）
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
    
    # ラグ特徴量の作成（時系列変化を捉える）
    print(f"    🔄 ラグ特徴量の作成中...")
    
    # 顧客IDと基準年月でソート
    df = df.sort_values(['顧客ID', '基準年月'])
    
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
    
    # Rolling Statistics（ローリング統計）の追加
    print(f"    🔄 Rolling Statistics（ローリング統計）の作成中...")
    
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
    
    # 顧客の経験・状態特徴量の追加
    print(f"    🔄 顧客経験・状態特徴量の作成中...")
    
    # 1. 取引経験特徴量
    # 各顧客の取引月数（経験月数）
    df['取引月数'] = df.groupby('顧客ID').cumcount() + 1
    
    # 初回取引からの経過月数
    df['初回取引からの経過月数'] = df.groupby('顧客ID')['基準年月'].transform(
        lambda x: (x - x.min()).dt.days / 30.44  # 平均月日数で割る
    )
    
    # 総取引回数（顧客の経験レベル）
    df['総取引回数'] = df.groupby('顧客ID')['基準年月'].transform('count')
    
    # 2. 無活動期間特徴量
    # 前回レコードからの経過月数
    df['前回からの経過月数'] = df.groupby('顧客ID')['基準年月'].diff().dt.days / 30.44
    df['前回からの経過月数'] = df['前回からの経過月数'].fillna(0)  # 初回は0
    
    # 無活動期間のカテゴリ化
    df['無活動期間_カテゴリ'] = pd.cut(df['前回からの経過月数'], 
                                  bins=[0, 1, 3, 6, 12, float('inf')],
                                  labels=[0, 1, 2, 3, 4])  # 0:連続, 1:1ヶ月, 2:3ヶ月, 3:6ヶ月, 4:1年以上
    df['無活動期間_カテゴリ'] = df['無活動期間_カテゴリ'].fillna(0).astype(int)
    
    # 長期無活動フラグ（6ヶ月以上の空白）
    df['長期無活動フラグ'] = (df['前回からの経過月数'] >= 6).astype(int)
    
    # 3. 顧客状態特徴量
    # 投資経験レベル（初心者・中級者・上級者）
    df['投資経験レベル'] = pd.cut(df['取引月数'], 
                              bins=[0, 3, 12, float('inf')],
                              labels=[0, 1, 2])  # 0:初心者(3ヶ月以下), 1:中級者(12ヶ月以下), 2:上級者
    df['投資経験レベル'] = df['投資経験レベル'].fillna(0).astype(int)
    
    # 顧客の投資パフォーマンス履歴（累積平均損益率）
    df['累積平均損益率'] = df.groupby('顧客ID')['損益率'].expanding().mean().reset_index(0, drop=True)
    
    # 一貫性指標（損益率のボラティリティ）
    df['損益率_履歴標準偏差'] = df.groupby('顧客ID')['損益率'].expanding().std().reset_index(0, drop=True)
    df['損益率_履歴標準偏差'] = df['損益率_履歴標準偏差'].fillna(0)
    
    # 4. 特徴量の交互作用
    print(f"    🔄 特徴量交互作用の作成中...")
    
    # 住所コード × 投資方針の組み合わせ
    df['住所×投資方針'] = df['住所コード'].astype(str) + '_' + df['投資方針'].astype(str)
    df['住所×投資方針'] = df['住所×投資方針'].astype('category').cat.codes
    
    # 投資経験レベル × 損益率パフォーマンス
    df['経験×パフォーマンス'] = df['投資経験レベル'] * df['累積平均損益率']
    
    # 取引月数 × 損益率移動平均（経験豊富な顧客の最近のパフォーマンス）
    df['経験×最近パフォーマンス'] = df['取引月数'] * df['損益率_移動平均_3ヶ月']
    
    # 無活動期間 × 投資規模（復帰時の投資額パターン）
    df['無活動×投資規模'] = df['前回からの経過月数'] * df['取得価額_対数調整']
    
    # 年末 × 投資経験（年末の経験者行動）
    df['年末×経験'] = df['年末フラグ'] * df['投資経験レベル']
    
    # 5. 顧客セグメント特徴量
    # 高パフォーマンス経験者フラグ
    df['高パフォーマンス経験者'] = ((df['投資経験レベル'] >= 1) & (df['累積平均損益率'] > 0)).astype(int)
    
    # 復帰顧客フラグ（長期無活動後の取引）
    df['復帰顧客フラグ'] = ((df['長期無活動フラグ'] == 1) & (df['投資有無'] == 1)).astype(int)
    
    # 安定顧客フラグ（定期的な取引）
    df['安定顧客フラグ'] = ((df['前回からの経過月数'] <= 2) & (df['取引月数'] >= 6)).astype(int)
    
    # 6. 金額・パフォーマンス閾値特徴量（誤分類分析に基づく改良版）
    print(f"    🔄 金額・パフォーマンス閾値特徴量の作成中...")
    
    # より細かい閾値設定（誤分類分析結果を基に調整）
    df['投資金額_レベル'] = pd.cut(df['時価価額_処理済み'], 
                                bins=[0, 40, 100, 200, 325, float('inf')],  # TN平均41, FP平均325を基準
                                labels=[0, 1, 2, 3, 4]).fillna(0).astype(int)
    
    df['損益率_レベル'] = pd.cut(df['損益率'], 
                             bins=[-1, 0.01, 0.05, 0.089, 0.15, float('inf')],  # TN平均0.01, FP平均0.089を基準
                             labels=[0, 1, 2, 3, 4]).fillna(0).astype(int)
    
    # 誤分類パターンの直接的なモデリング
    # FP削減：「高額だが実際は取引しない」パターンの識別
    df['FP_リスクスコア'] = (
        (df['時価価額_処理済み'] >= 200) *  # 高額フラグ
        (df['損益率'] >= 0.05) *           # 中程度の損益率
        (1 - df['投資有無']) *             # 実際は投資していない（学習時のみ意味がある）
        3.0  # 重み付け
    ).astype(float)
    
    # FN削減：「少額でも実際は取引する」パターンの識別
    df['FN_リスクスコア'] = (
        (df['時価価額_処理済み'] < 200) *   # 少額フラグ
        (df['損益率'] >= 0.03) *           # 適度な損益率
        df['投資有無'] *                   # 実際に投資している（学習時のみ意味がある）
        2.0  # 重み付け
    ).astype(float)
    
    # 投資傾向の連続値スコア
    df['投資傾向スコア'] = (
        np.log1p(df['時価価額_処理済み']) * 0.3 +  # 投資金額の対数
        df['損益率'] * 100 * 0.4 +                # 損益率を100倍
        df['累積平均損益率'] * 50 * 0.2 +          # 履歴パフォーマンス
        df['取引月数'] * 0.1                       # 経験値
    )
    
    # 市場環境適応スコア
    df['市場適応スコア'] = (
        df['損益率_移動平均_3ヶ月'] * 50 +          # 最近のパフォーマンス
        (df['投資活動_3ヶ月'] / 3) * 20 +           # 最近の活動レベル
        (1 - df['損益率_移動標準偏差_3ヶ月']) * 10   # 安定性（低ボラティリティが良い）
    )
    
    # 顧客リスクプロファイル
    df['リスクプロファイル'] = pd.cut(
        df['損益率_履歴標準偏差'] + df['時価価額_移動標準偏差_3ヶ月'] / 1000,
        bins=[0, 0.05, 0.15, 0.3, float('inf')],
        labels=[0, 1, 2, 3]  # 0:安定志向, 1:やや積極, 2:積極, 3:投機的
    ).fillna(0).astype(int)
    
    # 従来の単純フラグは残す（比較用）
    df['高額投資フラグ'] = (df['時価価額_処理済み'] >= 300).astype(int)
    df['高損益率フラグ'] = (df['損益率'] >= 0.08).astype(int)
    df['高額×高損益'] = ((df['時価価額_処理済み'] >= 300) & (df['損益率'] >= 0.08)).astype(int)
    
    # 7. False Positive削減に特化した攻撃的特徴量
    print(f"    🔄 FP削減特化特徴量の作成中...")
    
    # 「高額保有だが取引しない」パターンの強化
    df['非取引リスクスコア'] = np.where(
        df['投資有無'] == 0,  # 取引していない場合のみ
        (df['時価価額_処理済み'] / 100) *  # 投資金額を100で割って正規化
        (df['損益率'] + 0.1) *             # 損益率（負の値対策で+0.1）
        (df['取引月数'] / 10),              # 経験年数で重み付け
        -1.0  # 取引している場合は負の値
    )
    
    # 「投資しないパターン」の確率的モデリング（強化版）
    df['非投資確率推定'] = 1 / (1 + np.exp(-(
        -df['時価価額_処理済み'] / 500 +     # 係数を倍増（より強力に）
        -df['損益率'] * 10 +                # 係数を倍増（より強力に）
        df['長期無活動フラグ'] * 3 +         # 重み増加
        -df['投資活動_3ヶ月'] / 2 +          # より敏感に
        -df['投資有無'] * 5                  # 実際の投資有無を強く反映
    )))
    
    # 極端値の制御
    df['非投資確率推定'] = np.clip(df['非投資確率推定'], 0.001, 0.999)
    
    # 他の新特徴量のNaN・無限値処理
    df['非取引リスクスコア'] = df['非取引リスクスコア'].replace([np.inf, -np.inf], -1.0).fillna(-1.0)
    df['投資傾向スコア'] = df['投資傾向スコア'].replace([np.inf, -np.inf], 0).fillna(0)
    df['市場適応スコア'] = df['市場適応スコア'].replace([np.inf, -np.inf], 0).fillna(0)
    df['FP_リスクスコア'] = df['FP_リスクスコア'].replace([np.inf, -np.inf], 0).fillna(0)
    df['FN_リスクスコア'] = df['FN_リスクスコア'].replace([np.inf, -np.inf], 0).fillna(0)
    
    # 投資パターンの反転特徴量（逆説的アプローチ）
    df['投資抑制因子'] = (
        (df['時価価額_処理済み'] > df['時価価額_移動平均_6ヶ月'] * 1.5) * 2 +  # 大幅増加は抑制
        (df['損益率'] > df['累積平均損益率'] * 2) * 2 +                    # 急激な利益は抑制
        (df['損益率_移動標準偏差_3ヶ月'] > 0.2) * 1 +                    # 高ボラティリティは抑制
        (df['前回からの経過月数'] > 6) * 1                               # 長期無活動は抑制
    ).astype(float)
    
    # NaNや無限値の処理
    df['投資抑制因子'] = df['投資抑制因子'].replace([np.inf, -np.inf], 0).fillna(0)
    
    # 8. 超強力FP削減特徴量（誤分類パターンの直接対策）
    print(f"    🔄 超強力FP削減特徴量の作成中...")
    
    # 高額非投資の典型パターンを数値化
    df['高額非投資典型度'] = (
        (df['時価価額_処理済み'] >= 300) * 0.4 +    # 高額投資
        (df['損益率'] >= 0.08) * 0.3 +              # 高損益率
        (1 - df['投資有無']) * 0.3                  # 実際は非投資
    ).astype(float)
    
    # 「絶対に投資しない」顧客の識別
    df['非投資確定スコア'] = (
        (df['時価価額_処理済み'] / 100) *           # 投資額の影響
        (df['損益率'] + 0.1) *                     # 損益率の影響
        (1 - df['投資有無']) *                     # 非投資の事実
        (df['前回からの経過月数'] / 12 + 1)         # 無活動期間の影響
    ).astype(float)
    
    # 投資確率の逆数（非投資確率の直接計算）
    df['投資回避確率'] = 1 - (
        df['投資有無'] * 0.5 +                     # 実際の投資
        np.clip(df['損益率'] * 2, -0.3, 0.3) +     # 損益率の正規化
        np.clip(1 - df['時価価額_処理済み'] / 1000, 0, 0.5)  # 高額ほど回避
    )
    df['投資回避確率'] = np.clip(df['投資回避確率'], 0, 1)
    
    # より極端な特徴量：「絶対予測するな」フラグ
    df['予測禁止フラグ'] = (
        (df['時価価額_処理済み'] >= 300) &          # 高額
        (df['損益率'] >= 0.08) &                  # 高損益率
        (df['投資有無'] == 0) &                   # 実際は非投資
        (df['前回からの経過月数'] >= 3)             # 長期無活動
    ).astype(int)
    
    print(f"    特徴量作成完了:")
    print(f"    - Lag Features: 1ヶ月前・2ヶ月前ラグ（取得価額、時価価額、損益率）")
    print(f"    - Change Rates: 1ヶ月間の変化率")
    print(f"    - Rolling Statistics: 移動平均（3・6ヶ月）、移動標準偏差（3ヶ月）")
    print(f"    - Rolling Extremes: 移動最大値・最小値（3ヶ月）")
    print(f"    - Activity Level: 投資活動レベル（3・6ヶ月）")
    print(f"    - Trend Flags: 増加/減少傾向フラグ")
    print(f"    - Customer Experience: 取引経験、無活動期間、投資履歴")
    print(f"    - Feature Interactions: 住所×投資方針、経験×パフォーマンス")
    print(f"    - Customer Segments: 高パフォーマンス経験者、復帰顧客、安定顧客")
    print(f"    - Threshold Features: 金額・損益率閾値、誤分類パターン対策")
    
    print(f"    年末フラグ: {df['年末フラグ'].sum()}件 ({df['年末フラグ'].sum()/len(df)*100:.1f}%)")
    print(f"    投資規模_細分類: 平均={df['投資規模_細分類'].mean():.2f}")
    print(f"    損失フラグ: {df['損失フラグ'].sum()}件 ({df['損失フラグ'].sum()/len(df)*100:.1f}%)")
    print(f"    投資効率_複合: 平均={df['投資効率_複合'].mean():.4f}")
    
    # 新しい閾値特徴量の分布確認
    print(f"    🔍 改良版閾値特徴量の分布:")
    print(f"    投資金額_レベル分布: {dict(df['投資金額_レベル'].value_counts().sort_index())}")
    print(f"    損益率_レベル分布: {dict(df['損益率_レベル'].value_counts().sort_index())}")
    print(f"    FP_リスクスコア: 平均={df['FP_リスクスコア'].mean():.2f}, 最大={df['FP_リスクスコア'].max():.1f}")
    print(f"    FN_リスクスコア: 平均={df['FN_リスクスコア'].mean():.2f}, 最大={df['FN_リスクスコア'].max():.1f}")
    print(f"    投資傾向スコア: 平均={df['投資傾向スコア'].mean():.2f}, 範囲=[{df['投資傾向スコア'].min():.1f}, {df['投資傾向スコア'].max():.1f}]")
    print(f"    リスクプロファイル分布: {dict(df['リスクプロファイル'].value_counts().sort_index())}")
    print(f"    🎯 FP削減特化特徴量:")
    print(f"    非取引リスクスコア: 平均={df['非取引リスクスコア'].mean():.2f}, 範囲=[{df['非取引リスクスコア'].min():.1f}, {df['非取引リスクスコア'].max():.1f}]")
    print(f"    非投資確率推定: 平均={df['非投資確率推定'].mean():.3f}, 範囲=[{df['非投資確率推定'].min():.3f}, {df['非投資確率推定'].max():.3f}]")
    print(f"    投資抑制因子: 平均={df['投資抑制因子'].mean():.2f}, 最大={df['投資抑制因子'].max():.0f}")
    print(f"    🚀 超強力FP削減特徴量:")
    print(f"    高額非投資典型度: 平均={df['高額非投資典型度'].mean():.3f}, 最大={df['高額非投資典型度'].max():.1f}")
    print(f"    非投資確定スコア: 平均={df['非投資確定スコア'].mean():.2f}, 最大={df['非投資確定スコア'].max():.1f}")
    print(f"    投資回避確率: 平均={df['投資回避確率'].mean():.3f}, 範囲=[{df['投資回避確率'].min():.3f}, {df['投資回避確率'].max():.3f}]")
    print(f"    予測禁止フラグ: {df['予測禁止フラグ'].sum()}件 ({df['予測禁止フラグ'].sum()/len(df)*100:.1f}%)")
    
    # 9. 🎯 確率分離度向上のための革新的特徴量（第2段階分析ベース）
    print(f"    🚀 確率分離度向上特化特徴量の作成中...")
    
    # 🔥 最重要特徴量との組み合わせ（第1段階で30.8%の重要度）
    df['前回経過×時価価額'] = df['前回からの経過月数'] * df['時価価額_処理済み']
    df['経験×前回経過'] = df['取引月数'] * df['前回からの経過月数']
    df['季節×投資頻度'] = df['month'] * df['投資活動_3ヶ月']
    
    # 💎 変化率特徴量（判別力向上）
    df['金額変化率×経験'] = ((df['時価価額_処理済み'] - df['時価価額_1ヶ月前']) / 
                         (df['時価価額_1ヶ月前'] + 1)) * df['取引月数']
    
    # 🎯 無活動パターン特徴量
    df['無活動フラグ×累積損益'] = (df['前回からの経過月数'] > 6).astype(int) * df['累積平均損益率']
    
    # 💡 誤分類パターン対策特徴量（分析結果ベース）
    # FP削減: 高時価価額だが経験が浅い（実際は0だが1と予測されやすい）
    df['高時価価額×低経験フラグ'] = ((df['時価価額_処理済み'] > df['時価価額_処理済み'].quantile(0.8)) & 
                              (df['取引月数'] < df['取引月数'].quantile(0.3))).astype(int)
    
    # FN削減: 低時価価額だが経験豊富（実際は1だが0と予測されやすい）
    df['低時価価額×高経験フラグ'] = ((df['時価価額_処理済み'] < df['時価価額_処理済み'].quantile(0.3)) & 
                              (df['取引月数'] > df['取引月数'].quantile(0.7))).astype(int)
    
    # 📊 損益率異常値フラグ（確率分離度向上）
    profit_q75 = df['損益率'].quantile(0.75)
    profit_q25 = df['損益率'].quantile(0.25)
    iqr = profit_q75 - profit_q25
    df['損益率外れ値フラグ'] = ((df['損益率'] > profit_q75 + 1.5 * iqr) | 
                          (df['損益率'] < profit_q25 - 1.5 * iqr)).astype(int)
    
    # 既存の交互作用特徴量も維持
    df['住所×月'] = df['住所コード'] * 100 + df['month']
    df['損益率×経験'] = df['損益率'] * df['取引月数']
    df['時価価額×履歴'] = df['時価価額_処理済み'] * df['損益率_履歴標準偏差']
    df['投資頻度×パフォーマンス'] = df['投資活動_3ヶ月'] * df['累積平均損益率']
    df['経験×季節性'] = df['投資経験レベル'] * df['month']
    
    # 無限値・NaN値の処理
    new_features = [
        '前回経過×時価価額', '経験×前回経過', '季節×投資頻度', '金額変化率×経験', 
        '無活動フラグ×累積損益', '高時価価額×低経験フラグ', '低時価価額×高経験フラグ', 
        '損益率外れ値フラグ', '住所×月', '損益率×経験', '時価価額×履歴', 
        '投資頻度×パフォーマンス', '経験×季節性'
    ]
    for col in new_features:
        df[col] = df[col].replace([np.inf, -np.inf], 0).fillna(0)
    
    print(f"    📊 確率分離度向上特徴量の分布:")
    print(f"    前回経過×時価価額: 平均={df['前回経過×時価価額'].mean():.1f}, 最大={df['前回経過×時価価額'].max():.0f}")
    print(f"    高時価価額×低経験フラグ: {df['高時価価額×低経験フラグ'].sum()}件 ({df['高時価価額×低経験フラグ'].sum()/len(df)*100:.1f}%)")
    print(f"    低時価価額×高経験フラグ: {df['低時価価額×高経験フラグ'].sum()}件 ({df['低時価価額×高経験フラグ'].sum()/len(df)*100:.1f}%)")
    print(f"    損益率外れ値フラグ: {df['損益率外れ値フラグ'].sum()}件 ({df['損益率外れ値フラグ'].sum()/len(df)*100:.1f}%)")
    
    print(f"    ✅ AUC向上特化特徴量作成完了:")
    print(f"    - 住所×月: 地域の季節性パターン")
    print(f"    - 損益率×経験: 経験に基づくパフォーマンス")
    print(f"    - 時価価額×履歴: 投資額とボラティリティの関係")
    print(f"    - 投資頻度×パフォーマンス: 活動レベルと成果の関係")
    print(f"    - 経験×季節性: 経験者の季節的行動パターン")
    
    return df

# =============================================================================
# 4. 時系列分割関数
# =============================================================================

def create_time_series_splits(data, period, test_size=0.2):
    """時系列を考慮した学習・検証データの分割"""
    period_data = data[data[f'train_term_{period}'] == 1].copy()
    
    # 基準年月でソート
    period_data = period_data.sort_values('基準年月')
    
    # 時系列順に分割（過去80%を学習、最新20%を検証）
    split_point = int(len(period_data) * (1 - test_size))
    
    train_data = period_data.iloc[:split_point]
    val_data = period_data.iloc[split_point:]
    
    return train_data, val_data

# =============================================================================
# 5. モデル学習・評価関数
# =============================================================================

def train_and_evaluate_two_stage_model(X_train, y_train, X_val, y_val, model_name="LightGBM"):
    """2段階モデルの学習と評価"""
    
    print(f"    🚀 2段階モデル学習開始...")
    
    # ===== 第1段階: 通常のモデル学習 =====
    print(f"    📊 第1段階: 通常モデル学習中...")
    stage1_model, _, stage1_metrics = train_and_evaluate_model(X_train, y_train, X_val, y_val, model_name)
    
    if stage1_model is None:
        return None, 0, {}
    
    # 第1段階の予測結果を取得
    stage1_pred_proba = stage1_model.predict_proba(X_val)[:, 1]
    stage1_threshold = stage1_metrics['threshold']
    stage1_pred = (stage1_pred_proba >= stage1_threshold).astype(int)
    
    print(f"    第1段階結果: Precision={stage1_metrics['precision']:.4f}, Recall={stage1_metrics['recall']:.4f}")
    print(f"    第1段階で1と予測: {sum(stage1_pred)}件")
    
    # ===== 第2段階: 第1段階で1と予測されたもののみで学習 =====
    print(f"    📊 第2段階: 精密化モデル学習中...")
    
    # 第1段階で1と予測されたサンプルのインデックス
    stage1_positive_mask_train = (stage1_model.predict_proba(X_train)[:, 1] >= stage1_threshold)
    stage1_positive_mask_val = stage1_pred == 1
    
    if sum(stage1_positive_mask_train) < 100 or sum(stage1_positive_mask_val) < 10:
        print(f"    ⚠️ 第1段階の正例が少なすぎます。通常モデルを返します。")
        return stage1_model, roc_auc_score(y_val, stage1_pred_proba), stage1_metrics
    
    # 第2段階の学習データ（第1段階で1と予測されたもののみ）
    X_train_stage2 = X_train[stage1_positive_mask_train]
    y_train_stage2 = y_train[stage1_positive_mask_train]
    X_val_stage2 = X_val[stage1_positive_mask_val]
    y_val_stage2 = y_val[stage1_positive_mask_val]
    
    print(f"    第2段階学習データ: {len(X_train_stage2)}件 (正例: {sum(y_train_stage2)}件)")
    print(f"    第2段階検証データ: {len(X_val_stage2)}件 (正例: {sum(y_val_stage2)}件)")
    
    # 第2段階モデルの学習（特別な設定で）
    print(f"    第2段階のクラス分布: 0={sum(y_train_stage2==0)}件, 1={sum(y_train_stage2==1)}件")
    stage2_positive_ratio = sum(y_train_stage2 == 1) / len(y_train_stage2) if len(y_train_stage2) > 0 else 0
    print(f"    第2段階の正例率: {stage2_positive_ratio:.3f}")
    
    stage2_model, _, stage2_metrics = train_and_evaluate_model_stage2(
        X_train_stage2, y_train_stage2, X_val_stage2, y_val_stage2, 
        f"{model_name}_Stage2"
    )
    
    if stage2_model is None:
        print(f"    ⚠️ 第2段階学習に失敗。通常モデルを返します。")
        return stage1_model, roc_auc_score(y_val, stage1_pred_proba), stage1_metrics
    
    # ===== 2段階予測の統合 =====
    print(f"    🔄 2段階予測の統合中...")
    
    # 全検証データに対する最終予測
    final_pred_proba = np.zeros(len(y_val))
    final_pred = np.zeros(len(y_val), dtype=int)
    
    # 第1段階で0と予測されたものは0のまま
    stage1_negative_mask = stage1_pred == 0
    final_pred_proba[stage1_negative_mask] = stage1_pred_proba[stage1_negative_mask]
    final_pred[stage1_negative_mask] = 0
    
    # 第1段階で1と予測されたもの → 第2段階で再分類
    if sum(stage1_positive_mask_val) > 0:
        stage2_pred_proba = stage2_model.predict_proba(X_val_stage2)[:, 1]
        stage2_threshold = stage2_metrics['threshold']
        stage2_pred = (stage2_pred_proba >= stage2_threshold).astype(int)
        
        print(f"    第2段階結果: {sum(stage2_pred)}件が1と予測 (入力{len(stage2_pred)}件中)")
        
        # 第2段階の予測確率と判定結果を使用
        final_pred_proba[stage1_positive_mask_val] = stage2_pred_proba
        final_pred[stage1_positive_mask_val] = stage2_pred
    
    print(f"    最終結果: {sum(final_pred)}件が1と予測 (全体{len(final_pred)}件中)")
    print(f"    　第1段階: {sum(stage1_pred)}件 → 第2段階: {sum(final_pred)}件 (削減: {sum(stage1_pred) - sum(final_pred)}件)")
    
    # 最終評価
    final_auc = roc_auc_score(y_val, final_pred_proba)
    final_cm = confusion_matrix(y_val, final_pred)
    tn, fp, fn, tp = final_cm.ravel()
    
    final_accuracy = (tp + tn) / (tp + tn + fp + fn)
    final_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    final_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    final_f1 = 2 * (final_precision * final_recall) / (final_precision + final_recall) if (final_precision + final_recall) > 0 else 0
    
    print(f"    🎯 2段階最終結果:")
    print(f"    ┌─────────────┬─────────────┐")
    print(f"    │  予測\\実際   │     0      │     1      │")
    print(f"    ├─────────────┼─────────────┤")
    print(f"    │     0       │   {tn:8d} │   {fn:8d} │")
    print(f"    │     1       │   {fp:8d} │   {tp:8d} │")
    print(f"    └─────────────┴─────────────┘")
    print(f"    Accuracy:  {final_accuracy:.4f}")
    print(f"    Precision: {final_precision:.4f} (改善: {final_precision - stage1_metrics['precision']:+.4f})")
    print(f"    Recall:    {final_recall:.4f} (変化: {final_recall - stage1_metrics['recall']:+.4f})")
    print(f"    F1-Score:  {final_f1:.4f} (改善: {final_f1 - stage1_metrics['f1_score']:+.4f})")
    print(f"    AUC:       {final_auc:.4f}")
    
    # 第1段階vs第2段階の詳細比較分析
    print(f"\n    📊 第1段階 vs 第2段階 詳細比較:")
    print(f"    ┌─────────────┬─────────────┬─────────────┬─────────────┐")
    print(f"    │     指標     │   第1段階    │   第2段階    │    最終     │")
    print(f"    ├─────────────┼─────────────┼─────────────┼─────────────┤")
    print(f"    │ Precision   │   {stage1_metrics['precision']:8.4f}   │   {stage2_metrics['precision']:8.4f}   │   {final_precision:8.4f}   │")
    print(f"    │ Recall      │   {stage1_metrics['recall']:8.4f}   │   {stage2_metrics['recall']:8.4f}   │   {final_recall:8.4f}   │")
    print(f"    │ F1-Score    │   {stage1_metrics['f1_score']:8.4f}   │   {stage2_metrics['f1_score']:8.4f}   │   {final_f1:8.4f}   │")
    print(f"    │ 予測1件数   │   {sum(stage1_pred):8d}   │   {sum(final_pred[stage1_positive_mask_val]) if sum(stage1_positive_mask_val) > 0 else 0:8d}   │   {sum(final_pred):8d}   │")
    print(f"    └─────────────┴─────────────┴─────────────┴─────────────┘")
    
    # 段階別の改善効果分析
    stage2_contribution = sum(stage1_pred) - sum(final_pred)
    fp_reduction_rate = stage2_contribution / sum(stage1_pred) * 100 if sum(stage1_pred) > 0 else 0
    
    print(f"\n    🎯 2段階モデルの効果分析:")
    print(f"    - 第2段階での絞り込み: {stage2_contribution}件削減 ({fp_reduction_rate:.1f}%削減)")
    print(f"    - 最終予測率: {sum(final_pred) / len(final_pred) * 100:.1f}% (元データに対する割合)")
    
    # 確率分離度の改善
    if 'probability_separation' in stage2_metrics:
        print(f"    - 第2段階確率分離度: {stage2_metrics['probability_separation']:.4f}")
        print(f"    - 2段階統合効果: {'成功' if final_f1 > stage1_metrics['f1_score'] else '要改善'}")
    
    # AUCが低い原因の特定
    print(f"\n    🔍 AUC向上のための分析:")
    print(f"    - 現在のAUC: {final_auc:.4f} ({'不十分' if final_auc < 0.6 else '要改善' if final_auc < 0.7 else '良好'})")
    if final_auc < 0.7:
        print(f"    - 推定原因: データの判別性不足、特徴量の情報量不足")
        print(f"    - 改善提案: より強力な特徴量、外部データ統合、モデル手法変更")
        print(f"    - 現在の確率分離度: {stage2_metrics.get('probability_separation', 0):.4f} (目標: >0.1)")
    
    print(f"    - ビジネス価値: False Positive削減 {stage2_contribution}件 = コスト削減効果")
    
    # 2段階モデルを返す（予測用）
    two_stage_model = {
        'stage1_model': stage1_model,
        'stage2_model': stage2_model,
        'stage1_threshold': stage1_threshold,
        'stage2_threshold': stage2_threshold,
        'model_type': '2stage'
    }
    
    final_metrics = {
        'accuracy': final_accuracy,
        'precision': final_precision,
        'recall': final_recall,
        'f1_score': final_f1,
        'threshold': stage2_threshold,
        'confusion_matrix': final_cm,
        'feature_importance': stage1_metrics.get('feature_importance'),
        'stage1_metrics': stage1_metrics,
        'stage2_metrics': stage2_metrics
    }
    
    return two_stage_model, final_auc, final_metrics

def train_and_evaluate_model_stage2(X_train, y_train, X_val, y_val, model_name="LightGBM"):
    """第2段階専用のモデル学習関数（確率精密化が目的）"""
    
    # クラス分布の確認
    print(f"    🔧 第2段階専用学習開始...")
    print(f"    元のデータ分布: 0={sum(y_train==0)}件, 1={sum(y_train==1)}件")
    
    # 第2段階では、候補内での順位付けが目的
    positive_ratio = sum(y_train == 1) / len(y_train) if len(y_train) > 0 else 0
    print(f"    第2段階正例率: {positive_ratio:.3f} (候補内での実際の投資率)")
    
    # 🎯 第2段階: アンダーサンプリングで高品質データに絞る
    print(f"    第2段階: アンダーサンプリングで高品質データに絞る（False Positive削減重視）")
    
    # データクリーニング（第2段階専用・徹底版）
    X_train_clean = X_train.copy()
    X_val_clean = X_val.copy()
    
    print(f"    🔧 第2段階データクリーニング中...")
    
    # NaN値の確認
    nan_counts_train = X_train_clean.isnull().sum()
    if nan_counts_train.sum() > 0:
        print(f"    ⚠️ 第2段階学習データのNaN値: {nan_counts_train.sum()}個")
        for col in nan_counts_train[nan_counts_train > 0].index[:5]:  # 最初の5つだけ表示
            print(f"       {col}: {nan_counts_train[col]}個")
    
    # 数値列の徹底的なNaN/Inf処理
    numeric_columns = X_train_clean.select_dtypes(include=[np.number]).columns
    
    for col in numeric_columns:
        # 無限値をNaNに変換
        X_train_clean[col] = X_train_clean[col].replace([np.inf, -np.inf], np.nan)
        X_val_clean[col] = X_val_clean[col].replace([np.inf, -np.inf], np.nan)
        
        # ラグ特徴量とその他の特徴量で異なる補完方法を適用
        if 'ヶ月前' in col or '変化率' in col or '移動' in col or '投資活動' in col:
            # 時系列関連特徴量は0で補完
            fill_value = 0
        else:
            # その他は中央値で補完
            fill_value = X_train_clean[col].median()
            if pd.isna(fill_value):
                fill_value = 0
        
        X_train_clean[col] = X_train_clean[col].fillna(fill_value)
        X_val_clean[col] = X_val_clean[col].fillna(fill_value)
    
    # カテゴリ列のNaN値処理
    categorical_columns = X_train_clean.select_dtypes(include=['object', 'category']).columns
    for col in categorical_columns:
        X_train_clean[col] = X_train_clean[col].fillna(-1)
        X_val_clean[col] = X_val_clean[col].fillna(-1)
    
    # 最終確認
    final_nan_count = X_train_clean.isnull().sum().sum()
    final_inf_count = np.isinf(X_train_clean.select_dtypes(include=[np.number])).sum().sum()
    
    print(f"    ✅ 第2段階クリーニング後: NaN={final_nan_count}個, Inf={final_inf_count}個")
    
    if final_nan_count > 0 or final_inf_count > 0:
        print(f"    ❌ まだNaNまたは無限値が残っています。強制的に0で補完します。")
        # 強制的に全てのNaN/Infを0で置換
        for col in X_train_clean.columns:
            if X_train_clean[col].dtype in ['float64', 'float32', 'int64', 'int32']:
                X_train_clean[col] = X_train_clean[col].replace([np.inf, -np.inf], 0).fillna(0)
                X_val_clean[col] = X_val_clean[col].replace([np.inf, -np.inf], 0).fillna(0)
            else:
                X_train_clean[col] = X_train_clean[col].fillna(-1)
                X_val_clean[col] = X_val_clean[col].fillna(-1)
    
    # カテゴリ変数のエンコーディング（LogisticRegression対応）
    object_columns = X_train_clean.select_dtypes(include=['object']).columns
    if len(object_columns) > 0:
        print(f"    🔧 カテゴリ変数のエンコーディング: {len(object_columns)}列")
        from sklearn.preprocessing import LabelEncoder
        
        for col in object_columns:
            # 文字列を数値に変換
            le = LabelEncoder()
            
            # 学習データとテストデータを結合してエンコーディング
            combined_values = pd.concat([X_train_clean[col], X_val_clean[col]]).astype(str)
            le.fit(combined_values)
            
            X_train_clean[col] = le.transform(X_train_clean[col].astype(str))
            X_val_clean[col] = le.transform(X_val_clean[col].astype(str))
            
            # 数値型に変換
            X_train_clean[col] = pd.to_numeric(X_train_clean[col], errors='coerce').fillna(-1).astype(int)
            X_val_clean[col] = pd.to_numeric(X_val_clean[col], errors='coerce').fillna(-1).astype(int)
    
    # 最終的な型確認
    object_cols_remaining = X_train_clean.select_dtypes(include=['object']).columns
    if len(object_cols_remaining) > 0:
        print(f"    ⚠️ まだobject型の列があります: {list(object_cols_remaining)}")
        for col in object_cols_remaining:
            X_train_clean[col] = X_train_clean[col].astype(str).astype('category').cat.codes
            X_val_clean[col] = X_val_clean[col].astype(str).astype('category').cat.codes
    
    print(f"    ✅ 第2段階データ準備完了: 全て数値型に変換済み")
    
    # 🎯 第2段階アンダーサンプリング適用
    if positive_ratio < 0.4:  # 第2段階でも不均衡が残っている場合
        undersampler_ratio = min(0.6, positive_ratio * 2.5)  # 正例の2.5倍まで
        print(f"    📉 第2段階アンダーサンプリング: 負例を{undersampler_ratio:.1f}倍に削減")
        
        undersampler = RandomUnderSampler(
            sampling_strategy=undersampler_ratio,
            random_state=42
        )
        X_train_balanced, y_train_balanced = undersampler.fit_resample(X_train_clean, y_train)
        print(f"    第2段階サンプリング後: 0={sum(y_train_balanced == 0)}件, 1={sum(y_train_balanced == 1)}件")
        
        final_ratio = sum(y_train_balanced == 1) / sum(y_train_balanced == 0)
        print(f"    第2段階最終比率: {final_ratio:.3f}")
    else:
        print(f"    📊 第2段階: バランス良好のため軽微な削減のみ")
        undersampler = RandomUnderSampler(
            sampling_strategy=0.9,  # 軽微な削減
            random_state=42
        )
        X_train_balanced, y_train_balanced = undersampler.fit_resample(X_train_clean, y_train)
        print(f"    第2段階軽微削減後: 0={sum(y_train_balanced == 0)}件, 1={sum(y_train_balanced == 1)}件")
    
    # 第2段階専用のモデル設定（False Positive削減重視）
    base_model_name = model_name.replace("_Stage2", "")
    use_class_weight = True  # 第2段階は常にclass_weightを使用
    
    if base_model_name == "LightGBM":
        # 第2段階は保守的なモデル（False Positive削減重視）
        model = lgb.LGBMClassifier(
            objective='binary',
            metric='binary_logloss',
            class_weight={0: 1, 1: 3},  # 正例により高い重みを付与
            num_leaves=7,  # 非常に小さなモデル（過学習防止）
            learning_rate=0.05,  # 低い学習率（安定化）
            n_estimators=50,  # 少ないエポック
            min_child_samples=100,  # 高い最小サンプル数
            reg_alpha=1.0,  # L1正則化
            reg_lambda=1.0,  # L2正則化
            verbose=-1,
            random_state=42
        )
    elif base_model_name == "RandomForest":
        # RandomForestも保守的設定
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(
            n_estimators=30,       # 非常に少ないツリー
            max_depth=2,           # 非常に浅い木
            min_samples_split=300, # 非常に高い分割最小サンプル
            min_samples_leaf=100,  # 非常に高い葉の最小サンプル
            max_features='sqrt',   # 特徴量数制限
            class_weight={0: 1, 1: 5},  # 正例をさらに重視
            random_state=42
        )
    elif base_model_name == "LogisticRegression":
        # LogisticRegressionも保守的設定
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(
            class_weight={0: 1, 1: 3},
            C=0.1,  # 強い正則化
            random_state=42,
            max_iter=1000
        )
    else:
        # デフォルトは保守的LightGBM
        model = lgb.LGBMClassifier(
            objective='binary',
            metric='binary_logloss',
            class_weight={0: 1, 1: 5},  # 正例をさらに重視
            num_leaves=3,                # 極端に保守的
            learning_rate=0.01,          # 非常に低い学習率
            n_estimators=30,             # 非常に少ないツリー
            min_child_samples=200,       # 非常に高い制約
            reg_alpha=2.0,               # 強いL1正則化
            reg_lambda=2.0,              # 強いL2正則化
            verbose=-1,
            random_state=42
        )
    
    # モデル学習
    model.fit(X_train_balanced, y_train_balanced)
    
    # 予測
    y_val_pred_proba = model.predict_proba(X_val_clean)[:, 1]
    
    print(f"    第2段階予測確率統計: 平均={y_val_pred_proba.mean():.4f}, 範囲=[{y_val_pred_proba.min():.4f}, {y_val_pred_proba.max():.4f}]")
    
    # 第2段階専用の閾値選択（バランス重視）
    # 🎯 確率分離度向上のための極端に高い閾値設定
    thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    best_f1 = 0
    best_threshold = 0.7  # デフォルトを高く設定
    best_metrics = {}
    best_cm = None
    
    print(f"    第2段階閾値探索（False Positive削減特化）:")
    print(f"    閾値 | Precision | Recall | F1-Score | 予測1件数")
    print(f"    -----|-----------|--------|---------|---------")
    
    for threshold in thresholds:
        y_val_pred = (y_val_pred_proba >= threshold).astype(int)
        
        if sum(y_val_pred) == 0:  # 全て0予測の場合
            print(f"    {threshold:4.2f} | 全て0予測  | -      | -       | 0")
            continue
            
        cm_temp = confusion_matrix(y_val, y_val_pred)
        tn, fp, fn, tp = cm_temp.ravel()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"    {threshold:4.2f} | {precision:9.4f} | {recall:6.4f} | {f1_score:7.4f} | {sum(y_val_pred):8d}")
        
        # 第2段階ではバランス重視（Precision向上 + Recall保持）
        if precision >= 0.35 and recall >= 0.3 and f1_score > best_f1:
            # 理想的なバランス
            best_f1 = f1_score
            best_threshold = threshold
            best_metrics = {
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score
            }
            best_cm = cm_temp
        elif precision >= 0.30 and recall >= 0.4 and f1_score > best_f1:
            # Precision向上優先
            best_f1 = f1_score
            best_threshold = threshold
            best_metrics = {
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score
            }
            best_cm = cm_temp
        elif precision >= 0.28 and recall >= 0.5 and f1_score > best_f1:
            # 最低限のPrecision向上
            best_f1 = f1_score
            best_threshold = threshold
            best_metrics = {
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score
            }
            best_cm = cm_temp
    
    # 最適閾値が見つからない場合のフォールバック（実際にPrecisionが良い閾値を探す）
    if best_f1 == 0:
        print(f"    ⚠️ 厳しい条件で閾値が見つかりません。Precision重視で再探索...")
        
        # より緩い条件で再探索
        fallback_thresholds = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55]
        best_precision = 0
        
        for threshold in fallback_thresholds:
            y_val_pred_temp = (y_val_pred_proba >= threshold).astype(int)
            
            if sum(y_val_pred_temp) == 0:
                continue
                
            cm_temp = confusion_matrix(y_val, y_val_pred_temp)
            tn, fp, fn, tp = cm_temp.ravel()
            precision_temp = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall_temp = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1_temp = 2 * (precision_temp * recall_temp) / (precision_temp + recall_temp) if (precision_temp + recall_temp) > 0 else 0
            
            print(f"    フォールバック {threshold:4.2f}: P={precision_temp:.4f}, R={recall_temp:.4f}, 予測1={sum(y_val_pred_temp)}")
            
            # 最低限のPrecision向上があれば採用（Recall重視）
            if precision_temp > best_precision and precision_temp >= 0.28 and recall_temp >= 0.2:
                best_precision = precision_temp
                best_threshold = threshold
                best_metrics = {
                    'threshold': threshold,
                    'precision': precision_temp,
                    'recall': recall_temp,
                    'f1_score': f1_temp
                }
                best_cm = cm_temp
                best_f1 = f1_temp
        
        # それでも見つからない場合は0.5を強制使用
        if best_f1 == 0:
            print(f"    最終フォールバック: 閾値0.5を強制使用")
            best_threshold = 0.5
            y_val_pred = (y_val_pred_proba >= best_threshold).astype(int)
            
            if sum(y_val_pred) > 0:
                cm = confusion_matrix(y_val, y_val_pred)
                tn, fp, fn, tp = cm.ravel()
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            else:
                precision, recall, f1_score = 0, 0, 0
                cm = confusion_matrix(y_val, y_val_pred)
            
            best_metrics = {
                'threshold': best_threshold,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score
            }
            best_cm = cm
    
    # 最終結果
    val_auc = roc_auc_score(y_val, y_val_pred_proba)
    tn, fp, fn, tp = best_cm.ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
    
    print(f"    第2段階最終結果:")
    print(f"    ┌─────────────┬─────────────┐")
    print(f"    │  予測\\実際   │     0      │     1      │")
    print(f"    ├─────────────┼─────────────┤")
    print(f"    │     0       │   {tn:8d} │   {fn:8d} │")
    print(f"    │     1       │   {fp:8d} │   {tp:8d} │")
    print(f"    └─────────────┴─────────────┘")
    print(f"    閾値={best_threshold:.2f}, Precision={best_metrics['precision']:.4f}, Recall={best_metrics['recall']:.4f}, F1={best_metrics['f1_score']:.4f}")
    
    # 第2段階特徴量重要度の分析
    feature_importance = None
    if base_model_name in ["LightGBM", "RandomForest", "XGBoost"]:
        feature_importance = model.feature_importances_
        print(f"\n    📊 第2段階 {base_model_name} 特徴量重要度 TOP 10:")
        
        # 特徴量名と重要度を組み合わせてソート
        feature_importance_pairs = list(zip(feature_importance, X_train_clean.columns))
        feature_importance_pairs.sort(reverse=True, key=lambda x: x[0])
        
        for i, (importance, feature_name) in enumerate(feature_importance_pairs[:10]):
            # LightGBMの場合は正規化
            if base_model_name == "LightGBM":
                normalized_importance = importance / sum(feature_importance)
                print(f"    {i+1:2d}. {feature_name:25s}: {normalized_importance:.4f}")
            else:
                print(f"    {i+1:2d}. {feature_name:25s}: {importance:.4f}")
        
        # 上位5つの重要度合計
        top5_importance = sum([importance for importance, _ in feature_importance_pairs[:5]])
        if base_model_name == "LightGBM":
            normalized_top5 = top5_importance / sum(feature_importance)
            print(f"    上位5つ重要度: {normalized_top5:.4f} ({normalized_top5*100:.1f}%)")
        else:
            print(f"    上位5つ重要度: {top5_importance:.4f} ({top5_importance/sum(feature_importance)*100:.1f}%)")
    
    # 第2段階誤分類分析
    print(f"\n    🔍 第2段階誤分類分析:")
    y_val_pred_final = (y_val_pred_proba >= best_threshold).astype(int)
    false_negatives = (y_val == 1) & (y_val_pred_final == 0)  # 実際は1だが0と予測
    false_positives = (y_val == 0) & (y_val_pred_final == 1)  # 実際は0だが1と予測
    
    # False Negative分析（第2段階で見逃された投資家）
    if false_negatives.sum() > 0:
        print(f"    ❌ 第2段階で見逃された投資家: {false_negatives.sum()}件")
        
        fn_features = X_val_clean[false_negatives]
        correct_features = X_val_clean[(y_val == 1) & (y_val_pred_final == 1)]  # 正しく1と予測
        
        if len(correct_features) > 0:
            print(f"    ✅ 第2段階で正しく捕捉した投資家: {len(correct_features)}件")
            
            # 主要特徴量の比較
            key_features = ['時価価額_処理済み', '損益率', '累積平均損益率', '取引月数', '損益率_履歴標準偏差']
            print(f"    主要特徴量の比較（第2段階FN vs TP）:")
            for feature in key_features:
                if feature in fn_features.columns:
                    fn_mean = fn_features[feature].mean()
                    correct_mean = correct_features[feature].mean()
                    diff = abs(fn_mean - correct_mean)
                    print(f"      {feature}: FN平均={fn_mean:.4f}, TP平均={correct_mean:.4f} (差={diff:.4f})")
    else:
        print(f"    ✅ 第2段階で見逃された投資家: 0件（完璧な検出）")
    
    # False Positive分析（第2段階で誤って選ばれた非投資家）
    if false_positives.sum() > 0:
        print(f"\n    ❌ 第2段階で誤選択された非投資家: {false_positives.sum()}件")
        
        fp_features = X_val_clean[false_positives]
        correct_features = X_val_clean[(y_val == 0) & (y_val_pred_final == 0)]  # 正しく0と予測
        
        if len(correct_features) > 0:
            print(f"    ✅ 第2段階で正しく除外した非投資家: {len(correct_features)}件")
            
            # 主要特徴量の比較
            key_features = ['時価価額_処理済み', '損益率', '累積平均損益率', '取引月数', '損益率_履歴標準偏差']
            print(f"    主要特徴量の比較（第2段階FP vs TN）:")
            for feature in key_features:
                if feature in fp_features.columns:
                    fp_mean = fp_features[feature].mean()
                    correct_mean = correct_features[feature].mean()
                    diff = abs(fp_mean - correct_mean)
                    print(f"      {feature}: FP平均={fp_mean:.4f}, TN平均={correct_mean:.4f} (差={diff:.4f})")
                    
            # 第2段階特有の問題を特定
            print(f"\n    🎯 第2段階の改善ポイント:")
            print(f"    - False Positive率: {false_positives.sum() / len(y_val) * 100:.2f}%")
            print(f"    - False Negative率: {false_negatives.sum() / len(y_val) * 100:.2f}%")
            print(f"    - 第2段階での絞り込み効果: {len(y_val) - sum(y_val_pred_final)}件削減")
    else:
        print(f"    ✅ 第2段階で誤選択された非投資家: 0件（完璧な除外）")
    
    # 第2段階の予測確率分布分析
    print(f"\n    📊 第2段階予測確率の詳細分析:")
    if len(y_val[y_val == 1]) > 0 and len(y_val[y_val == 0]) > 0:
        positive_probs = y_val_pred_proba[y_val == 1]
        negative_probs = y_val_pred_proba[y_val == 0]
        print(f"    正例の予測確率: 平均={positive_probs.mean():.4f}, 中央値={np.median(positive_probs):.4f}")
        print(f"    負例の予測確率: 平均={negative_probs.mean():.4f}, 中央値={np.median(negative_probs):.4f}")
        prob_separation = positive_probs.mean() - negative_probs.mean()
        print(f"    確率分離度: {prob_separation:.4f} ({'良好' if prob_separation > 0.1 else '要改善' if prob_separation > 0.05 else '不十分'})")
    else:
        prob_separation = 0
        print(f"    確率分離度: 計算不可（正例または負例が0件）")
    
    return model, val_auc, {
        'accuracy': accuracy,
        'precision': best_metrics['precision'],
        'recall': best_metrics['recall'],
        'f1_score': best_metrics['f1_score'],
        'threshold': best_threshold,
        'confusion_matrix': best_cm,
        'feature_importance': feature_importance,
        'stage': 2,  # 第2段階識別用
        'probability_separation': prob_separation
    }

def analyze_asset_segments(X_train, y_train):
    """🔍 資産別セグメントの投資パターン分析"""
    
    print(f"\n    🔍 資産別セグメント分析開始...")
    
    # 時価価額を基準とした資産分析
    asset_column = '時価価額_処理済み'
    if asset_column not in X_train.columns:
        asset_column = '時価価額'
    
    if asset_column not in X_train.columns:
        print(f"    ⚠️ 資産列が見つかりません: {list(X_train.columns)}")
        return None
    
    assets = X_train[asset_column].values
    
    # 資産分布の基本統計
    print(f"    📊 資産分布の基本統計:")
    print(f"    平均: {assets.mean():.2f}, 中央値: {np.median(assets):.2f}")
    print(f"    標準偏差: {assets.std():.2f}")
    print(f"    範囲: [{assets.min():.2f}, {assets.max():.2f}]")
    
    # パーセンタイル分析
    percentiles = [10, 25, 33, 50, 67, 75, 90, 95]
    print(f"    📈 パーセンタイル分析:")
    for p in percentiles:
        value = np.percentile(assets, p)
        print(f"    {p:2d}%ile: {value:8.2f}")
    
    # セグメント候補の投資率分析
    print(f"\n    🎯 セグメント候補別投資率分析:")
    
    segment_configs = [
        # 3分割
        {"name": "3分割-33%", "thresholds": [np.percentile(assets, 33), np.percentile(assets, 67)]},
        {"name": "3分割-25%", "thresholds": [np.percentile(assets, 25), np.percentile(assets, 75)]},
        # 4分割
        {"name": "4分割-25%", "thresholds": [np.percentile(assets, 25), np.percentile(assets, 50), np.percentile(assets, 75)]},
        # 投資率ベース（極端な分割）
        {"name": "極端分割", "thresholds": [np.percentile(assets, 10), np.percentile(assets, 90)]},
    ]
    
    best_config = None
    best_separation = 0
    
    for config in segment_configs:
        thresholds = config["thresholds"]
        segments = []
        
        if len(thresholds) == 2:
            # 3分割
            mask_low = assets <= thresholds[0]
            mask_mid = (assets > thresholds[0]) & (assets <= thresholds[1])
            mask_high = assets > thresholds[1]
            segments = [
                {"name": "低資産", "mask": mask_low},
                {"name": "中資産", "mask": mask_mid},
                {"name": "高資産", "mask": mask_high}
            ]
        elif len(thresholds) == 3:
            # 4分割
            mask_low = assets <= thresholds[0]
            mask_mid1 = (assets > thresholds[0]) & (assets <= thresholds[1])
            mask_mid2 = (assets > thresholds[1]) & (assets <= thresholds[2])
            mask_high = assets > thresholds[2]
            segments = [
                {"name": "低資産", "mask": mask_low},
                {"name": "中低資産", "mask": mask_mid1},
                {"name": "中高資産", "mask": mask_mid2},
                {"name": "高資産", "mask": mask_high}
            ]
        
        print(f"\n    📋 {config['name']} セグメント:")
        investment_rates = []
        
        for segment in segments:
            mask = segment["mask"]
            if sum(mask) > 0:
                segment_investment_rate = y_train[mask].mean()
                investment_rates.append(segment_investment_rate)
                print(f"    {segment['name']:6s}: {sum(mask):5d}件, 投資率: {segment_investment_rate:.3f}")
            else:
                investment_rates.append(0)
                print(f"    {segment['name']:6s}: {sum(mask):5d}件, 投資率: 0.000 (データなし)")
        
        # セグメント間の投資率分離度計算
        if len(investment_rates) >= 2:
            separation = max(investment_rates) - min(investment_rates)
            print(f"    投資率分離度: {separation:.3f}")
            
            if separation > best_separation:
                best_separation = separation
                best_config = config
    
    print(f"\n    🏆 最適セグメント: {best_config['name'] if best_config else 'なし'}")
    print(f"    最高分離度: {best_separation:.3f}")
    
    return best_config

def train_segmented_models(X_train, y_train, X_val, y_val, asset_config, model_name="RandomForest"):
    """🚀 資産セグメント別モデル学習"""
    
    print(f"\n    🚀 {model_name} セグメント別モデル学習開始...")
    
    asset_column = '時価価額_処理済み'
    if asset_column not in X_train.columns:
        asset_column = '時価価額'
    
    assets_train = X_train[asset_column].values
    assets_val = X_val[asset_column].values
    thresholds = asset_config["thresholds"]
    
    # セグメント定義
    if len(thresholds) == 2:
        segments = [
            {"name": "低資産", "train_mask": assets_train <= thresholds[0], 
             "val_mask": assets_val <= thresholds[0]},
            {"name": "中資産", "train_mask": (assets_train > thresholds[0]) & (assets_train <= thresholds[1]),
             "val_mask": (assets_val > thresholds[0]) & (assets_val <= thresholds[1])},
            {"name": "高資産", "train_mask": assets_train > thresholds[1],
             "val_mask": assets_val > thresholds[1]}
        ]
    
    segment_models = {}
    segment_results = {}
    overall_predictions = np.zeros(len(y_val))
    overall_probabilities = np.zeros(len(y_val))
    
    for i, segment in enumerate(segments):
        seg_name = segment["name"]
        train_mask = segment["train_mask"]
        val_mask = segment["val_mask"]
        
        print(f"\n    📊 {seg_name}セグメント学習:")
        print(f"    学習データ: {sum(train_mask)}件 (投資率: {y_train[train_mask].mean():.3f})")
        print(f"    検証データ: {sum(val_mask)}件")
        
        if sum(train_mask) < 100 or sum(val_mask) < 10:
            print(f"    ⚠️ データ不足によりスキップ")
            continue
        
        # セグメント専用データ
        X_train_seg = X_train[train_mask]
        y_train_seg = y_train[train_mask]
        X_val_seg = X_val[val_mask]
        y_val_seg = y_val[val_mask]
        
        # セグメント特化モデル設定
        if y_train_seg.sum() < 10:  # 正例が少ない場合
            print(f"    ⚠️ 正例不足: 保守的設定適用")
            model = RandomForestClassifier(
                n_estimators=50,
                max_depth=5,
                min_samples_split=20,
                min_samples_leaf=10,
                class_weight='balanced',
                random_state=42
            )
        else:
            # セグメント特化アグレッシブ設定
            investment_rate = y_train_seg.mean()
            print(f"    🎯 投資率: {investment_rate:.3f} → 特化設定適用")
            
            if investment_rate > 0.4:  # 高投資率セグメント
                model = RandomForestClassifier(
                    n_estimators=150,
                    max_depth=12,
                    min_samples_split=5,
                    min_samples_leaf=3,
                    max_features='sqrt',
                    class_weight={0: 1, 1: 2},  # 軽い正例重み
                    random_state=42
                )
            elif investment_rate > 0.2:  # 中投資率セグメント
                model = RandomForestClassifier(
                    n_estimators=200,
                    max_depth=15,
                    min_samples_split=8,
                    min_samples_leaf=4,
                    max_features='sqrt',
                    class_weight='balanced',
                    random_state=42
                )
            else:  # 低投資率セグメント
                model = RandomForestClassifier(
                    n_estimators=300,
                    max_depth=20,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    max_features='sqrt',
                    class_weight={0: 1, 1: 5},  # 強い正例重み
                    random_state=42
                )
        
        # データクリーニング（セグメント別）
        X_train_clean = X_train_seg.copy()
        X_val_clean = X_val_seg.copy()
        
        numeric_columns = X_train_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            X_train_clean[col] = X_train_clean[col].replace([np.inf, -np.inf], np.nan).fillna(0)
            X_val_clean[col] = X_val_clean[col].replace([np.inf, -np.inf], np.nan).fillna(0)
        
        # モデル学習
        try:
            model.fit(X_train_clean, y_train_seg)
            
            # 予測
            y_pred_proba = model.predict_proba(X_val_clean)[:, 1]
            
            # セグメント専用閾値最適化
            best_f1 = 0
            best_threshold = 0.5
            
            for threshold in np.arange(0.1, 0.9, 0.05):
                y_pred = (y_pred_proba >= threshold).astype(int)
                if sum(y_pred) > 0 and sum(y_val_seg) > 0:
                    f1 = f1_score(y_val_seg, y_pred)
                    if f1 > best_f1:
                        best_f1 = f1
                        best_threshold = threshold
            
            # 最終予測
            y_pred_final = (y_pred_proba >= best_threshold).astype(int)
            
            # セグメント結果評価
            if sum(y_val_seg) > 0:
                precision = precision_score(y_val_seg, y_pred_final, zero_division=0)
                recall = recall_score(y_val_seg, y_pred_final, zero_division=0)
                f1 = f1_score(y_val_seg, y_pred_final, zero_division=0)
                auc = roc_auc_score(y_val_seg, y_pred_proba) if len(np.unique(y_val_seg)) > 1 else 0
                
                print(f"    📈 {seg_name}結果: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}, AUC={auc:.3f}")
                print(f"    最適閾値: {best_threshold:.2f}")
                
                # 確率分離度分析
                if len(np.unique(y_val_seg)) > 1:
                    pos_probs = y_pred_proba[y_val_seg == 1]
                    neg_probs = y_pred_proba[y_val_seg == 0]
                    separation = pos_probs.mean() - neg_probs.mean()
                    print(f"    確率分離度: {separation:.3f}")
                
                segment_results[seg_name] = {
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'auc': auc,
                    'threshold': best_threshold,
                    'separation': separation if len(np.unique(y_val_seg)) > 1 else 0
                }
            
            # 全体予測に統合
            overall_predictions[val_mask] = y_pred_final
            overall_probabilities[val_mask] = y_pred_proba
            segment_models[seg_name] = {
                'model': model,
                'threshold': best_threshold
            }
            
        except Exception as e:
            print(f"    ❌ {seg_name}エラー: {e}")
            continue
    
    # 全体結果の評価
    print(f"\n    🎯 セグメント統合結果:")
    
    if sum(overall_predictions) > 0:
        overall_accuracy = accuracy_score(y_val, overall_predictions)
        overall_precision = precision_score(y_val, overall_predictions, zero_division=0)
        overall_recall = recall_score(y_val, overall_predictions, zero_division=0)
        overall_f1 = f1_score(y_val, overall_predictions, zero_division=0)
        overall_auc = roc_auc_score(y_val, overall_probabilities) if len(np.unique(y_val)) > 1 else 0
        
        cm = confusion_matrix(y_val, overall_predictions)
        tn, fp, fn, tp = cm.ravel()
        
        print(f"    ┌─────────────┬─────────────┐")
        print(f"    │  予測\\実際   │     0      │     1      │")
        print(f"    ├─────────────┼─────────────┤")
        print(f"    │     0       │   {tn:8d} │   {fn:8d} │")
        print(f"    │     1       │   {fp:8d} │   {tp:8d} │")
        print(f"    └─────────────┴─────────────┘")
        print(f"    Accuracy:  {overall_accuracy:.4f}")
        print(f"    Precision: {overall_precision:.4f}")
        print(f"    Recall:    {overall_recall:.4f}")
        print(f"    F1-Score:  {overall_f1:.4f}")
        print(f"    AUC:       {overall_auc:.4f}")
        
        # 全体確率分離度
        if len(np.unique(y_val)) > 1:
            pos_probs = overall_probabilities[y_val == 1]
            neg_probs = overall_probabilities[y_val == 0]
            overall_separation = pos_probs.mean() - neg_probs.mean()
            print(f"    全体確率分離度: {overall_separation:.4f}")
        
        return {
            'models': segment_models,
            'overall_metrics': {
                'accuracy': overall_accuracy,
                'precision': overall_precision,
                'recall': overall_recall,
                'f1_score': overall_f1,
                'auc': overall_auc,
                'confusion_matrix': cm,
                'probability_separation': overall_separation if len(np.unique(y_val)) > 1 else 0
            },
            'segment_results': segment_results,
            'asset_config': asset_config
        }
    else:
        print(f"    ❌ 全体予測に失敗")
        return None

def train_and_evaluate_advanced_model(X_train, y_train, X_val, y_val, model_name="LightGBM"):
    """🚀 確率分離度向上のための革新的単一モデル（極端な不均衡維持戦略）"""
    
    print(f"    🎯 革新的確率分離戦略開始...")
    print(f"    元のデータ分布: 0={sum(y_train==0)}件, 1={sum(y_train==1)}件")
    
    # Step 1: データクリーニング（最小限）
    X_train_clean = X_train.copy()
    X_val_clean = X_val.copy()
    
    # 数値列のNaN/Inf処理（簡略版）
    numeric_columns = X_train_clean.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        X_train_clean[col] = X_train_clean[col].replace([np.inf, -np.inf], np.nan).fillna(0)
        X_val_clean[col] = X_val_clean[col].replace([np.inf, -np.inf], np.nan).fillna(0)
    
    # Step 2: 🎯 極端な不均衡維持 + 軽微なアンダーサンプリング
    minority_ratio = sum(y_train == 1) / sum(y_train == 0)
    print(f"    元の正例比率: {minority_ratio:.3f}")
    
    # 軽微なアンダーサンプリングのみ（ノイズ除去目的）
    undersampler = RandomUnderSampler(
        sampling_strategy=0.9,  # 軽微な削減
        random_state=42
    )
    X_train_final, y_train_final = undersampler.fit_resample(X_train_clean, y_train)
    final_ratio = sum(y_train_final == 1) / sum(y_train_final == 0)
    print(f"    📉 軽微アンダーサンプリング後: 0={sum(y_train_final == 0)}件, 1={sum(y_train_final == 1)}件")
    print(f"    最終正例比率: {final_ratio:.3f} (極端な不均衡を維持)")
    
    # Step 3: 🔥 確率分離度向上のための極端にアグレッシブなモデル設定
    if model_name == "LightGBM":
        model = lgb.LGBMClassifier(
            objective='binary',
            metric='binary_logloss',
            # 🎯 確率分離度向上のための革新的パラメータ
            num_leaves=127,           # 大幅増加（複雑なパターン学習）
            learning_rate=0.15,       # 高学習率
            n_estimators=300,         # 多数のツリー
            min_child_samples=5,      # 低制約（細かいパターン）
            subsample=0.8,            # サブサンプリング
            colsample_bytree=0.8,     # 特徴量サブサンプリング
            reg_alpha=0.1,            # 軽い正則化
            reg_lambda=0.1,           # 軽い正則化
            class_weight='balanced',   # クラス重み調整
            random_state=42,
            verbose=-1
        )
    elif model_name == "RandomForest":
        model = RandomForestClassifier(
            n_estimators=200,         # 多数のツリー
            max_depth=15,             # 深い木
            min_samples_split=10,     # 低制約
            min_samples_leaf=5,       # 低制約
            max_features='sqrt',      # 特徴量サブサンプリング
            class_weight='balanced',  # クラス重み調整
            random_state=42
        )
    elif model_name == "XGBoost":
        model = xgb.XGBClassifier(
            objective='binary:logistic',
            learning_rate=0.1,
            max_depth=8,              # 深い木
            n_estimators=200,         # 多数のツリー
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=sum(y_train_final == 0) / sum(y_train_final == 1),
            random_state=42
        )
    else:  # LogisticRegression
        model = LogisticRegression(
            class_weight='balanced',
            C=0.5,                    # 中程度の正則化
            random_state=42,
            max_iter=1000
        )
    
    # Step 4: モデル学習
    model.fit(X_train_final, y_train_final)
    
    # Step 5: 🎯 確率分離度重視の閾値選択
    y_val_pred_proba = model.predict_proba(X_val_clean)[:, 1]
    
    print(f"    📊 予測確率の統計:")
    print(f"    平均: {y_val_pred_proba.mean():.4f}")
    print(f"    標準偏差: {y_val_pred_proba.std():.4f}")
    print(f"    範囲: [{y_val_pred_proba.min():.4f}, {y_val_pred_proba.max():.4f}]")
    
    # 確率分離度を直接計算
    positive_probs = y_val_pred_proba[y_val == 1]
    negative_probs = y_val_pred_proba[y_val == 0]
    prob_separation = positive_probs.mean() - negative_probs.mean()
    
    print(f"    🎯 確率分離度分析:")
    print(f"    正例の予測確率: 平均={positive_probs.mean():.4f}, 標準偏差={positive_probs.std():.4f}")
    print(f"    負例の予測確率: 平均={negative_probs.mean():.4f}, 標準偏差={negative_probs.std():.4f}")
    print(f"    確率分離度: {prob_separation:.4f} ({'🎉良好' if prob_separation > 0.1 else '⚠️要改善' if prob_separation > 0.05 else '❌不十分'})")
    
    # AUC重視の閾値選択（確率分離度が十分な場合のみ）
    if prob_separation > 0.05:
        # 確率分離度が良好な場合：F1最適化
        thresholds = np.arange(0.1, 0.9, 0.05)
        best_f1 = 0
        best_threshold = 0.5
        
        for threshold in thresholds:
            y_val_pred = (y_val_pred_proba >= threshold).astype(int)
            if sum(y_val_pred) > 0:
                cm = confusion_matrix(y_val, y_val_pred)
                tn, fp, fn, tp = cm.ravel()
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = threshold
        
        print(f"    🎯 F1最適化: 最適閾値={best_threshold:.2f}, F1={best_f1:.4f}")
    else:
        # 確率分離度が不十分な場合：Recall優先（従来通り）
        best_threshold = 0.3
        print(f"    ⚠️ 確率分離度不十分: Recall優先閾値={best_threshold:.2f}")
    
    # 最終評価
    y_val_pred = (y_val_pred_proba >= best_threshold).astype(int)
    cm = confusion_matrix(y_val, y_val_pred)
    tn, fp, fn, tp = cm.ravel()
    
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    val_auc = roc_auc_score(y_val, y_val_pred_proba)
    
    print(f"    📊 最終結果:")
    print(f"    ┌─────────────┬─────────────┐")
    print(f"    │  予測\\実際   │     0      │     1      │")
    print(f"    ├─────────────┼─────────────┤")
    print(f"    │     0       │   {tn:8d} │   {fn:8d} │")
    print(f"    │     1       │   {fp:8d} │   {tp:8d} │")
    print(f"    └─────────────┴─────────────┘")
    print(f"    Accuracy:  {accuracy:.4f}")
    print(f"    Precision: {precision:.4f}")
    print(f"    Recall:    {recall:.4f}")
    print(f"    F1-Score:  {f1_score:.4f}")
    print(f"    AUC:       {val_auc:.4f}")
    print(f"    確率分離度: {prob_separation:.4f}")
    
    return model, val_auc, {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'threshold': best_threshold,
        'confusion_matrix': cm,
        'probability_separation': prob_separation,
        'feature_importance': getattr(model, 'feature_importances_', None)
    }

def train_and_evaluate_model(X_train, y_train, X_val, y_val, model_name="LightGBM"):
    """クラス不均衡対策付きモデルの学習と評価（単一段階）"""
    
    # クラス分布の確認
    print(f"    元のデータ分布: 0={sum(y_train==0)}件, 1={sum(y_train==1)}件")
    
    # SMOTE適用前にNaN値と無限値を処理
    print(f"    🔧 SMOTE適用前のデータクリーニング中...")
    
    # X_trainとX_valをコピーして処理
    X_train_clean = X_train.copy()
    X_val_clean = X_val.copy()
    
    # NaN値の確認と処理
    nan_counts_train = X_train_clean.isnull().sum()
    inf_counts_train = np.isinf(X_train_clean.select_dtypes(include=[np.number])).sum()
    
    if nan_counts_train.sum() > 0:
        print(f"    ⚠️ 学習データのNaN値: {nan_counts_train.sum()}個")
        for col in nan_counts_train[nan_counts_train > 0].index:
            print(f"       {col}: {nan_counts_train[col]}個")
    
    if inf_counts_train.sum() > 0:
        print(f"    ⚠️ 学習データの無限値: {inf_counts_train.sum()}個")
        for col in inf_counts_train[inf_counts_train > 0].index:
            print(f"       {col}: {inf_counts_train[col]}個")
    
    # 数値列のNaN値と無限値を適切に補完
    numeric_columns = X_train_clean.select_dtypes(include=[np.number]).columns
    
    for col in numeric_columns:
        # 無限値をNaNに変換
        X_train_clean[col] = X_train_clean[col].replace([np.inf, -np.inf], np.nan)
        X_val_clean[col] = X_val_clean[col].replace([np.inf, -np.inf], np.nan)
        
        # ラグ特徴量とその他の特徴量で異なる補完方法を適用
        if 'ヶ月前' in col:
            # ラグ特徴量は0で補完（新規顧客・初期データの意味）
            fill_value = 0
            print(f"       {col}: 新規顧客のため0で補完")
        elif '変化率' in col:
            # 変化率は0で補完（変化なしの意味）
            fill_value = 0
            print(f"       {col}: 変化なしとして0で補完")
        elif '移動' in col:
            # 移動統計は現在値で補完
            current_col = col.replace('_移動平均_3ヶ月', '').replace('_移動平均_6ヶ月', '')
            current_col = current_col.replace('_移動標準偏差_3ヶ月', '').replace('_移動最大値_3ヶ月', '').replace('_移動最小値_3ヶ月', '')
            if current_col in ['取得価額', '時価価額']:
                current_col += '_処理済み'
            
            if current_col in X_train_clean.columns:
                # 対応する現在値の中央値で補完
                fill_value = X_train_clean[current_col].median()
                if pd.isna(fill_value):
                    fill_value = 0
            else:
                fill_value = 0
        elif '投資活動' in col:
            # 投資活動レベルは0で補完（活動なしの意味）
            fill_value = 0
        else:
            # その他は中央値で補完
            fill_value = X_train_clean[col].median()
            if pd.isna(fill_value):
                fill_value = 0
        
        X_train_clean[col] = X_train_clean[col].fillna(fill_value)
        X_val_clean[col] = X_val_clean[col].fillna(fill_value)
    
    # カテゴリ列のNaN値を-1で補完
    categorical_columns = X_train_clean.select_dtypes(include=['object', 'category']).columns
    for col in categorical_columns:
        X_train_clean[col] = X_train_clean[col].fillna(-1)
        X_val_clean[col] = X_val_clean[col].fillna(-1)
    
    # LogisticRegression用のカテゴリエンコーディング
    if model_name.replace("_Stage2", "") == "LogisticRegression":
        print(f"    🔧 LogisticRegression用カテゴリエンコーディング開始...")
        
        # object型の列をエンコーディング
        object_columns = X_train_clean.select_dtypes(include=['object']).columns
        if len(object_columns) > 0:
            print(f"    🔧 カテゴリ変数のエンコーディング: {len(object_columns)}列")
            from sklearn.preprocessing import LabelEncoder
            
            for col in object_columns:
                # 文字列を数値に変換
                le = LabelEncoder()
                
                # 学習データとテストデータを結合してエンコーディング
                combined_values = pd.concat([X_train_clean[col], X_val_clean[col]]).astype(str)
                le.fit(combined_values)
                
                X_train_clean[col] = le.transform(X_train_clean[col].astype(str))
                X_val_clean[col] = le.transform(X_val_clean[col].astype(str))
                
                # 数値型に変換
                X_train_clean[col] = pd.to_numeric(X_train_clean[col], errors='coerce').fillna(-1).astype(int)
                X_val_clean[col] = pd.to_numeric(X_val_clean[col], errors='coerce').fillna(-1).astype(int)
        
        # 最終的な型確認
        object_cols_remaining = X_train_clean.select_dtypes(include=['object']).columns
        if len(object_cols_remaining) > 0:
            print(f"    ⚠️ まだobject型の列があります: {list(object_cols_remaining)}")
            for col in object_cols_remaining:
                X_train_clean[col] = X_train_clean[col].astype(str).astype('category').cat.codes
                X_val_clean[col] = X_val_clean[col].astype(str).astype('category').cat.codes
        
        print(f"    ✅ LogisticRegression用データ準備完了")
    
    # データクリーニング後の確認
    final_nan_count = X_train_clean.isnull().sum().sum()
    final_inf_count = np.isinf(X_train_clean.select_dtypes(include=[np.number])).sum().sum()
    
    print(f"    ✅ クリーニング後: NaN={final_nan_count}個, Inf={final_inf_count}個")
    
    if final_nan_count > 0 or final_inf_count > 0:
        print(f"    ❌ まだNaNまたは無限値が残っています。強制的に0で補完します。")
        # 強制的に全てのNaN/Infを0で置換
        for col in X_train_clean.columns:
            if X_train_clean[col].dtype in ['float64', 'float32', 'int64', 'int32']:
                X_train_clean[col] = X_train_clean[col].replace([np.inf, -np.inf], 0).fillna(0)
                X_val_clean[col] = X_val_clean[col].replace([np.inf, -np.inf], 0).fillna(0)
            else:
                X_train_clean[col] = X_train_clean[col].fillna(-1)
                X_val_clean[col] = X_val_clean[col].fillna(-1)
        
        # 再度確認
        final_nan_count = X_train_clean.isnull().sum().sum()
        final_inf_count = np.isinf(X_train_clean.select_dtypes(include=[np.number])).sum().sum()
        print(f"    ✅ 強制クリーニング後: NaN={final_nan_count}個, Inf={final_inf_count}個")
        
        if final_nan_count > 0 or final_inf_count > 0:
            print(f"    ❌ まだNaNまたは無限値が残っています。LogisticRegressionをスキップします。")
            return None, 0, {}
    
    # SMOTEでオーバーサンプリング（FP削減のため更に控えめに調整）
    # 少数クラスの割合を確認して適切な比率を設定
    minority_ratio = sum(y_train == 1) / sum(y_train == 0)
    print(f"    少数クラス比率: {minority_ratio:.3f}")
    
    # 🎯 アンダーサンプリング + SMOTE の組み合わせ戦略
    print(f"    🔄 確率分離度向上のためのサンプリング戦略...")
    
    # Step 1: アンダーサンプリングで負例のノイズを削減
    if minority_ratio < 0.4:  # 不均衡が大きい場合のみアンダーサンプリング
        # 負例を削減して質の高いデータに絞る
        undersampler_ratio = min(0.5, minority_ratio * 3)  # 正例の3倍まで
        print(f"    📉 アンダーサンプリング適用: 負例を{undersampler_ratio:.1f}倍に削減")
        
        undersampler = RandomUnderSampler(
            sampling_strategy=undersampler_ratio,
            random_state=42
        )
        X_train_under, y_train_under = undersampler.fit_resample(X_train_clean, y_train)
        print(f"    アンダーサンプリング後: 0={sum(y_train_under == 0)}件, 1={sum(y_train_under == 1)}件")
        
        # Step 2: アンダーサンプリング後にSMOTEで微調整
        minority_ratio_after = sum(y_train_under == 1) / sum(y_train_under == 0)
        print(f"    アンダーサンプリング後の正例比率: {minority_ratio_after:.3f}")
        
        if minority_ratio_after < 0.7:  # まだ不均衡なら軽くSMOTE
            smote_ratio = min(0.8, minority_ratio_after + 0.2)
            print(f"    📈 SMOTE微調整: {smote_ratio:.1f}まで増加")
            smote = SMOTE(sampling_strategy=smote_ratio, random_state=42)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train_under, y_train_under)
            print(f"    最終バランス: 0={sum(y_train_balanced == 0)}件, 1={sum(y_train_balanced == 1)}件")
        else:
            print(f"    📊 バランス良好: SMOTE不要")
            X_train_balanced, y_train_balanced = X_train_under, y_train_under
    else:
        # 既にバランスが良い場合は軽いアンダーサンプリングのみ
        print(f"    📊 軽微なアンダーサンプリング: ノイズ削減のみ")
        undersampler = RandomUnderSampler(
            sampling_strategy=0.8,  # 少し削減
            random_state=42
        )
        X_train_balanced, y_train_balanced = undersampler.fit_resample(X_train_clean, y_train)
        print(f"    ノイズ削減後: 0={sum(y_train_balanced == 0)}件, 1={sum(y_train_balanced == 1)}件")
    
    # 最終的なバランス確認
    final_ratio = sum(y_train_balanced == 1) / sum(y_train_balanced == 0)
    print(f"    🎯 最終正例比率: {final_ratio:.3f} ({'バランス良好' if final_ratio > 0.3 else '要注意'})")
    
    # SMOTEを適用しない場合はclass_weightでバランス調整
    use_class_weight = False  # アンダーサンプリングを使用したのでclass_weightは不要
    
    # モデル名から基本的なモデルタイプを抽出（2段階対応）
    base_model_name = model_name.replace("_Stage2", "")
    
    if base_model_name == "LightGBM":
        model = lgb.LGBMClassifier(
            objective='binary',
            metric='binary_logloss',
            class_weight='balanced' if use_class_weight else None,
            num_leaves=31,  # 控えめに設定（過学習防止）
            learning_rate=0.05,  # 学習率を下げる（安定化）
            n_estimators=150,  # 適度な値
            verbose=-1,
            random_state=42
        )
    elif base_model_name == "RandomForest":
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,  # 深度を制限（過学習防止）
            class_weight='balanced' if use_class_weight else None,
            random_state=42
        )
    elif base_model_name == "LogisticRegression":
        model = LogisticRegression(
            class_weight='balanced' if use_class_weight else None,
            random_state=42,
            max_iter=1000
        )
    elif base_model_name == "XGBoost":
        # XGBoostの場合、scale_pos_weightを動的に計算
        if use_class_weight:
            scale_pos_weight = sum(y_train_balanced == 0) / sum(y_train_balanced == 1)
        else:
            scale_pos_weight = 1.0
            
        model = xgb.XGBClassifier(
            objective='binary:logistic',
            learning_rate=0.05,
            max_depth=6,
            n_estimators=100,
            scale_pos_weight=scale_pos_weight,
            random_state=42
        )
    else:
        # 未知のモデル名の場合はデフォルトでLightGBMを使用
        print(f"    ⚠️ 未知のモデル名: {model_name}。LightGBMを使用します。")
        model = lgb.LGBMClassifier(
            objective='binary',
            metric='binary_logloss',
            class_weight='balanced' if use_class_weight else None,
            num_leaves=31,
            learning_rate=0.05,
            n_estimators=150,
            verbose=-1,
            random_state=42
        )
    
    # バランスされたデータでモデル学習
    model.fit(X_train_balanced, y_train_balanced)
    
    # 検証データでの予測（クリーニング済みデータを使用）
    y_val_pred_proba = model.predict_proba(X_val_clean)[:, 1]
    
    # 予測確率の分布を確認
    print(f"    📊 予測確率の統計:")
    print(f"    平均: {y_val_pred_proba.mean():.4f}")
    print(f"    中央値: {np.median(y_val_pred_proba):.4f}")
    print(f"    標準偏差: {y_val_pred_proba.std():.4f}")
    print(f"    最小値: {y_val_pred_proba.min():.4f}")
    print(f"    最大値: {y_val_pred_proba.max():.4f}")
    
    # 予測確率の分布
    print(f"    📊 予測確率の分布:")
    print(f"    0.0-0.1: {(y_val_pred_proba < 0.1).sum():4d}件 ({(y_val_pred_proba < 0.1).sum()/len(y_val_pred_proba)*100:.1f}%)")
    print(f"    0.1-0.2: {((y_val_pred_proba >= 0.1) & (y_val_pred_proba < 0.2)).sum():4d}件 ({((y_val_pred_proba >= 0.1) & (y_val_pred_proba < 0.2)).sum()/len(y_val_pred_proba)*100:.1f}%)")
    print(f"    0.2-0.3: {((y_val_pred_proba >= 0.2) & (y_val_pred_proba < 0.3)).sum():4d}件 ({((y_val_pred_proba >= 0.2) & (y_val_pred_proba < 0.3)).sum()/len(y_val_pred_proba)*100:.1f}%)")
    print(f"    0.3-0.4: {((y_val_pred_proba >= 0.3) & (y_val_pred_proba < 0.4)).sum():4d}件 ({((y_val_pred_proba >= 0.3) & (y_val_pred_proba < 0.4)).sum()/len(y_val_pred_proba)*100:.1f}%)")
    print(f"    0.4-0.5: {((y_val_pred_proba >= 0.4) & (y_val_pred_proba < 0.5)).sum():4d}件 ({((y_val_pred_proba >= 0.4) & (y_val_pred_proba < 0.5)).sum()/len(y_val_pred_proba)*100:.1f}%)")
    print(f"    0.5以上: {(y_val_pred_proba >= 0.5).sum():4d}件 ({(y_val_pred_proba >= 0.5).sum()/len(y_val_pred_proba)*100:.1f}%)")
    
    # 最適な閾値を探索（より細かい間隔で探索）
    thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98]
    
    # より厳しい閾値も追加
    thresholds.extend([0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98])
    thresholds = sorted(list(set(thresholds)))  # 重複を除去してソート
    best_f1 = 0
    best_threshold = 0.5
    best_metrics = {}
    best_cm = None
    
    # 閾値ごとの詳細結果を表示
    print(f"    📈 閾値探索結果:")
    print(f"    閾値 | Precision | Recall | F1-Score")
    print(f"    -----|-----------|--------|---------")
    
    for threshold in thresholds:
        y_val_pred = (y_val_pred_proba >= threshold).astype(int)
        cm_temp = confusion_matrix(y_val, y_val_pred)
        tn, fp, fn, tp = cm_temp.ravel()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # 閾値ごとの結果を表示
        print(f"    {threshold:4.2f} | {precision:9.4f} | {recall:6.4f} | {f1_score:8.4f}")
        
        # 極めて高Precision重視の閾値選択基準（FP削減最優先）
        if precision >= 0.50 and recall >= 0.05 and f1_score > best_f1:
            # 超高Precision優先（FP大幅削減）
            best_f1 = f1_score
            best_threshold = threshold
            best_metrics = {
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score
            }
            best_cm = cm_temp
        elif precision >= 0.40 and recall >= 0.10 and f1_score > best_f1:
            # 高Precision優先（FP削減重視）
            best_f1 = f1_score
            best_threshold = threshold
            best_metrics = {
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score
            }
            best_cm = cm_temp
        elif precision >= 0.30 and recall >= 0.15 and f1_score > best_f1:
            # 中程度Precision + 最低Recall
            best_f1 = f1_score
            best_threshold = threshold
            best_metrics = {
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score
            }
            best_cm = cm_temp
        elif f1_score > best_f1 and recall >= 0.05:  # 最終フォールバック
            best_f1 = f1_score
            best_threshold = threshold
            best_metrics = {
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score
            }
            best_cm = cm_temp
    
    # 最適な閾値で最終予測
    y_val_pred = (y_val_pred_proba >= best_threshold).astype(int)
    cm = best_cm if best_cm is not None else confusion_matrix(y_val, y_val_pred)
    
    # AUC計算
    val_auc = roc_auc_score(y_val, y_val_pred_proba)
    
    # 混同行列の計算
    cm = confusion_matrix(y_val, y_val_pred)
    
    # 混同行列の詳細計算
    tn, fp, fn, tp = cm.ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    
    # 最適な閾値での結果を表示
    print(f"    ┌─────────────┬─────────────┐")
    print(f"    │  予測\\実際   │     0      │     1      │")
    print(f"    ├─────────────┼─────────────┤")
    print(f"    │     0       │   {tn:8d} │   {fn:8d} │")
    print(f"    │     1       │   {fp:8d} │   {tp:8d} │")
    print(f"    └─────────────┴─────────────┘")
    print(f"    Best Threshold: {best_threshold:.2f}")
    print(f"    Accuracy:  {accuracy:.4f}")
    print(f"    Precision: {best_metrics['precision']:.4f}")
    print(f"    Recall:    {best_metrics['recall']:.4f}")
    print(f"    F1-Score:  {best_metrics['f1_score']:.4f}")
    
    # 閾値選択の理由を表示
    if best_metrics['precision'] >= 0.50 and best_metrics['recall'] >= 0.05:
        print(f"    🏆 選択理由: 超高Precision({best_metrics['precision']:.2f}) - FP大幅削減")
    elif best_metrics['precision'] >= 0.40 and best_metrics['recall'] >= 0.10:
        print(f"    🎯 選択理由: 高Precision({best_metrics['precision']:.2f})重視 - FP削減優先")
    elif best_metrics['precision'] >= 0.30 and best_metrics['recall'] >= 0.15:
        print(f"    ⚖️  選択理由: 中Precision({best_metrics['precision']:.2f}) + 最低Recall({best_metrics['recall']:.2f})")
    elif best_metrics['recall'] >= 0.05:
        print(f"    📈 選択理由: Recall({best_metrics['recall']:.2f}) >= 0.05 の最高F1-Score (フォールバック)")
    else:
        print(f"    ❌ 選択理由: 最高F1-Score（実用性が低い可能性）")
    
    # 特徴量重要度の計算（全モデルで表示）
    feature_importance = None
    if model_name == "RandomForest":
        feature_importance = model.feature_importances_
    elif model_name == "LightGBM":
        feature_importance = model.feature_importances_
    elif model_name == "XGBoost":
        feature_importance = model.feature_importances_
    
    if feature_importance is not None:
        print(f"\n    📊 {model_name} 特徴量重要度 TOP 10:")
        # 特徴量名と重要度を組み合わせてソート
        feature_importance_pairs = list(zip(feature_importance, range(len(feature_importance))))
        feature_importance_pairs.sort(reverse=True)
        
        feature_names = X_train_balanced.columns if hasattr(X_train_balanced, 'columns') else [f'feature_{i}' for i in range(len(feature_importance))]
        for i, (importance, idx) in enumerate(feature_importance_pairs[:10]):
            if idx < len(feature_names):
                feature_name = feature_names[idx]
                # LightGBMの場合は重要度を正規化
                if model_name == "LightGBM":
                    normalized_importance = importance / sum(feature_importance)
                    print(f"    {i+1:2d}. {feature_name:20s}: {normalized_importance:.4f}")
                else:
                    print(f"    {i+1:2d}. {feature_name:20s}: {importance:.4f}")
        
        # 重要度の合計を表示
        total_importance = sum(feature_importance)
        if model_name == "LightGBM":
            print(f"    重要度合計: {total_importance:.4f} (正規化後: 1.0000)")
        else:
            print(f"    重要度合計: {total_importance:.4f}")
        
        # 上位5つの特徴量の重要度合計
        top5_importance = sum([importance for importance, _ in feature_importance_pairs[:5]])
        if model_name == "LightGBM":
            normalized_top5 = top5_importance / total_importance
            print(f"    上位5つ重要度: {normalized_top5:.4f} ({normalized_top5*100:.1f}%)")
        else:
            print(f"    上位5つ重要度: {top5_importance:.4f} ({top5_importance/total_importance*100:.1f}%)")
    
    # 誤分類分析（実際は1だが0と予測されたケースの特徴量分析）
    print(f"\n    🔍 誤分類分析:")
    y_val_pred_final = (y_val_pred_proba >= best_threshold).astype(int)
    false_negatives = (y_val == 1) & (y_val_pred_final == 0)  # 実際は1だが0と予測
    false_positives = (y_val == 0) & (y_val_pred_final == 1)  # 実際は0だが1と予測
    
    # False Negative分析
    if false_negatives.sum() > 0:
        print(f"    ❌ 実際は1だが0と予測されたケース: {false_negatives.sum()}件")
        
        # 誤分類されたケースの特徴量統計
        fn_features = X_val[false_negatives]
        correct_features = X_val[(y_val == 1) & (y_val_pred_final == 1)]  # 正しく1と予測
        
        if len(correct_features) > 0:
            print(f"    ✅ 正しく1と予測されたケース: {len(correct_features)}件")
            
            # 主要特徴量の比較
            key_features = ['取得価額_処理済み', '時価価額_処理済み', '損益率', 'month']
            print(f"    主要特徴量の比較（False Negative vs True Positive）:")
            for feature in key_features:
                if feature in fn_features.columns:
                    fn_mean = fn_features[feature].mean()
                    correct_mean = correct_features[feature].mean()
                    print(f"      {feature}: FN平均={fn_mean:.4f}, TP平均={correct_mean:.4f}")
    else:
        print(f"    ✅ 実際は1だが0と予測されたケース: 0件（全て正しく予測）")
    
    # False Positive分析
    if false_positives.sum() > 0:
        print(f"\n    ❌ 実際は0だが1と予測されたケース: {false_positives.sum()}件")
        
        # 誤分類されたケースの特徴量統計
        fp_features = X_val[false_positives]
        correct_features = X_val[(y_val == 0) & (y_val_pred_final == 0)]  # 正しく0と予測
        
        if len(correct_features) > 0:
            print(f"    ✅ 正しく0と予測されたケース: {len(correct_features)}件")
            
            # 主要特徴量の比較
            key_features = ['取得価額_処理済み', '時価価額_処理済み', '損益率', 'month']
            print(f"    主要特徴量の比較（False Positive vs True Negative）:")
            for feature in key_features:
                if feature in fp_features.columns:
                    fp_mean = fp_features[feature].mean()
                    correct_mean = correct_features[feature].mean()
                    print(f"      {feature}: FP平均={fp_mean:.4f}, TN平均={correct_mean:.4f}")
    else:
        print(f"    ✅ 実際は0だが1と予測されたケース: 0件（全て正しく予測）")
    
    return model, val_auc, {
        'accuracy': accuracy,
        'precision': best_metrics['precision'],
        'recall': best_metrics['recall'],
        'f1_score': best_metrics['f1_score'],
        'threshold': best_threshold,
        'confusion_matrix': cm,
        'feature_importance': feature_importance
    }

# =============================================================================
# 6. メイン処理
# =============================================================================

print("\n🔄 各予測期間での学習・検証開始...")

# 🎯 第2段階分析に基づく革新的特徴量セット（確率分離度向上特化）
feature_columns = [
    # 🚀 第1段階最重要特徴量（RandomForest分析より）
    '前回からの経過月数',       # 30.8% - 最重要！
    '経験×季節性',            # 5.8% - 季節パターン
    
    # 💎 第2段階で有効な特徴量
    '時価価額_移動平均_3ヶ月',   # 第2段階1位
    '取得価額_1ヶ月前',        # 第2段階2位
    '住所×投資方針',          # 第2段階3位
    '時価価額_1ヶ月前',        # 第2段階4位
    '投資頻度×パフォーマンス',   # 第2段階7位
    
    # 🎯 確率分離度向上のための新強力特徴量
    '前回経過×時価価額',       # 最重要×金額の組み合わせ
    '経験×前回経過',          # 経験×活動間隔
    '季節×投資頻度',          # 季節性×活動性
    '金額変化率×経験',         # 投資規模変化×経験
    '無活動フラグ×累積損益',    # 休眠×パフォーマンス
    
    # 📊 基本重要特徴量
    '時価価額_処理済み',       # 基本金額
    '損益率',               # 基本パフォーマンス
    '投資有無',             # 基本投資状況
    '累積平均損益率',         # 履歴パフォーマンス
    '損益率_履歴標準偏差',     # パフォーマンス安定性
    '取引月数',             # 経験値
    
    # 🕒 時系列核心特徴量
    '損益率_1ヶ月前',         # 直前パフォーマンス
    '損益率_移動平均_3ヶ月',    # 短期トレンド
    '時価価額_移動標準偏差_3ヶ月', # 投資額変動
    
    # 🏠 地域・属性特徴量
    '住所コード', 'month', 'year',
    '住所×月',              # 地域季節性
    
    # 💡 誤分類パターン対策特徴量
    '高時価価額×低経験フラグ',   # FP削減用
    '低時価価額×高経験フラグ',   # FN削減用
    '損益率外れ値フラグ'        # 異常値検出
]

# 各期間の結果を保存
period_results = {}
trained_models = {}

# 使用するモデル
models_to_train = ["LightGBM", "RandomForest", "LogisticRegression", "XGBoost"]

for period in range(1, 7):
    print(f"\n📊 予測期間{period}の処理中...")
    
    # データ前処理
    train_processed = create_features(train_df)
    test_processed = create_features(test_df)
    
    # 時系列分割
    train_data, val_data = create_time_series_splits(train_processed, period)
    
    print(f"  学習データ: {train_data.shape[0]}件")
    print(f"  検証データ: {val_data.shape[0]}件")
    
    # 特徴量とターゲットの準備
    X_train = train_data[feature_columns]
    y_train = train_data['y']
    X_val = val_data[feature_columns]
    y_val = val_data['y']
    
    # 特徴量のスケーリング（LightGBMは不要だが、他のモデルのため）
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # スケーリング後のデータをDataFrameに変換
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=feature_columns, index=X_train.index)
    X_val_scaled_df = pd.DataFrame(X_val_scaled, columns=feature_columns, index=X_val.index)
    
    print(f"    特徴量スケーリング完了")
    print(f"    スケーリング前の統計: 平均={X_train.mean().mean():.4f}, 標準偏差={X_train.std().mean():.4f}")
    print(f"    スケーリング後の統計: 平均={X_train_scaled_df.mean().mean():.4f}, 標準偏差={X_train_scaled_df.std().mean():.4f}")
    
    # LightGBMは生データ、他のモデルも生データで試行（特徴量の意味を保持）
    X_train_lightgbm = X_train
    X_val_lightgbm = X_val
    # RandomForestも生データで試行（新特徴量の効果を確認）
    X_train_others = X_train  # X_train_scaled_df から変更
    X_val_others = X_val      # X_val_scaled_df から変更
    
    # 各モデルで学習・評価
    period_model_results = {}
    asset_config = None  # 初期化
    
    for model_name in models_to_train:
        try:
            print(f"\n    === {model_name} (資産セグメント別モデル) ===")
            
            # Step 1: 資産セグメント分析
            if model_name == "RandomForest":  # 最初のモデルでのみ分析
                asset_config = analyze_asset_segments(X_train_others, y_train)
            
            if asset_config is not None:
                # Step 2: セグメント別モデル学習
                if model_name == "LightGBM":
                    # LightGBMには後で対応
                    model, val_auc, metrics = train_and_evaluate_advanced_model(X_train_lightgbm, y_train, X_val_lightgbm, y_val, model_name)
                else:
                    segment_result = train_segmented_models(X_train_others, y_train, X_val_others, y_val, asset_config, model_name)
                    if segment_result:
                        model = segment_result
                        val_auc = segment_result['overall_metrics']['auc']
                        metrics = segment_result['overall_metrics']
                    else:
                        # フォールバック
                        model, val_auc, metrics = train_and_evaluate_advanced_model(X_train_others, y_train, X_val_others, y_val, model_name)
            else:
                # 🎯 フォールバック: 革新的単一モデル戦略
                if model_name == "LightGBM":
                    model, val_auc, metrics = train_and_evaluate_advanced_model(X_train_lightgbm, y_train, X_val_lightgbm, y_val, model_name)
                else:
                    model, val_auc, metrics = train_and_evaluate_advanced_model(X_train_others, y_train, X_val_others, y_val, model_name)
            
            print(f"    {model_name}: 最終AUC {val_auc:.4f}")
            
            period_model_results[model_name] = {
                'model': model,
                'val_auc': val_auc,
                'metrics': metrics
            }
            
        except Exception as e:
            print(f"    {model_name}: エラー - {e}")
            continue
    
    # 最良モデルを選択（F1-Scoreベース）
    if period_model_results:
        best_model_name = max(period_model_results.keys(), 
                             key=lambda x: period_model_results[x]['metrics']['f1_score'])
        best_model = period_model_results[best_model_name]['model']
        best_f1 = period_model_results[best_model_name]['metrics']['f1_score']
        
        print(f"  最良モデル: {best_model_name} (F1-Score: {best_f1:.4f})")
        
        # 結果保存
        period_results[f'period_{period}'] = {
            'train_size': len(train_data),
            'val_size': len(val_data),
            'best_model': best_model_name,
            'val_auc': period_model_results[best_model_name]['val_auc'],
            'best_f1': best_f1,
            'best_metrics': period_model_results[best_model_name]['metrics'],
            'all_models': period_model_results
        }
        trained_models[f'model_{period}'] = best_model

# =============================================================================
# 7. 結果サマリー
# =============================================================================

print("\n📋 各期間の結果サマリー:")
print("期間 | 学習件数 | 検証件数 | 最良モデル | 検証AUC | F1-Score | Accuracy | Precision | Recall")
print("-" * 100)
for period in range(1, 7):
    if f'period_{period}' in period_results:
        result = period_results[f'period_{period}']
        metrics = result['best_metrics']
        print(f"  {period}  | {result['train_size']:8d} | {result['val_size']:8d} | {result['best_model']:12s} | {result['val_auc']:.4f} | {result['best_f1']:.4f} | {metrics['accuracy']:.4f} | {metrics['precision']:.4f} | {metrics['recall']:.4f}")

# 平均F1-Score
if period_results:
    mean_f1 = np.mean([result['best_f1'] for result in period_results.values()])
    print(f"\n平均F1-Score: {mean_f1:.4f}")

# =============================================================================
# 8. 最終予測（test.csv）
# =============================================================================

print("\n🎯 最終予測開始...")

# テストデータの前処理
test_processed = create_features(test_df)

# 各期間のテストデータを予測
test_predictions = []

for period in range(1, 7):
    print(f"  期間{period}のテストデータ予測中...")
    
    # 該当期間のテストデータ
    test_period_data = test_processed[test_processed[f'test_term_{period}'] == 1]
    
    print(f"    期間{period}のテストデータ件数: {len(test_period_data)}件")
    
    if len(test_period_data) > 0 and f'model_{period}' in trained_models:
        X_test = test_period_data[feature_columns]
        model = trained_models[f'model_{period}']
        
        print(f"    特徴量の形状: {X_test.shape}")
        print(f"    特徴量の列名: {list(X_test.columns)}")
        
        # 予測確率（革新的単一モデル対応）
        test_pred_proba = model.predict_proba(X_test)[:, 1]
        
        print(f"    予測確率の統計: 平均={test_pred_proba.mean():.4f}, 標準偏差={test_pred_proba.std():.4f}")
        print(f"    予測確率の範囲: 最小={test_pred_proba.min():.4f}, 最大={test_pred_proba.max():.4f}")
        
        # 予測結果をDataFrameに変換
        test_pred_df = pd.DataFrame({
            'ID': test_period_data['ID'],
            'pred_proba': test_pred_proba
        })
        
        print(f"    期間{period}の予測結果件数: {len(test_pred_df)}件")
        print(f"    期間{period}のID範囲: {test_pred_df['ID'].min()} - {test_pred_df['ID'].max()}")
        
        test_predictions.append(test_pred_df)
    else:
        print(f"    期間{period}: テストデータまたはモデルが見つかりません")

# 全予測結果を結合
if test_predictions:
    print(f"\n📊 予測結果の結合:")
    for i, pred in enumerate(test_predictions):
        print(f"  期間{i+1}: {len(pred)}件, ID範囲: {pred['ID'].min()} - {pred['ID'].max()}")
    
    final_predictions = pd.concat(test_predictions, ignore_index=True)
    final_predictions = final_predictions.sort_values('ID')
    
    print(f"\n✅ 最終予測完了: {len(final_predictions)}件")
    print(f"最終ID範囲: {final_predictions['ID'].min()} - {final_predictions['ID'].max()}")
    
    # 予測結果の統計
    print(f"予測確率平均: {final_predictions['pred_proba'].mean():.4f}")
    print(f"予測確率標準偏差: {final_predictions['pred_proba'].std():.4f}")
    print(f"予測確率の範囲: 最小={final_predictions['pred_proba'].min():.4f}, 最大={final_predictions['pred_proba'].max():.4f}")
    
    # 予測確率の分布確認
    print(f"\n📊 予測確率の分布:")
    print(f"0.0-0.1: {(final_predictions['pred_proba'] < 0.1).sum():4d}件")
    print(f"0.1-0.2: {((final_predictions['pred_proba'] >= 0.1) & (final_predictions['pred_proba'] < 0.2)).sum():4d}件")
    print(f"0.2-0.3: {((final_predictions['pred_proba'] >= 0.2) & (final_predictions['pred_proba'] < 0.3)).sum():4d}件")
    print(f"0.3-0.4: {((final_predictions['pred_proba'] >= 0.3) & (final_predictions['pred_proba'] < 0.4)).sum():4d}件")
    print(f"0.4-0.5: {((final_predictions['pred_proba'] >= 0.4) & (final_predictions['pred_proba'] < 0.5)).sum():4d}件")
    print(f"0.5-0.6: {((final_predictions['pred_proba'] >= 0.5) & (final_predictions['pred_proba'] < 0.6)).sum():4d}件")
    print(f"0.6-0.7: {((final_predictions['pred_proba'] >= 0.6) & (final_predictions['pred_proba'] < 0.7)).sum():4d}件")
    print(f"0.7-0.8: {((final_predictions['pred_proba'] >= 0.7) & (final_predictions['pred_proba'] < 0.8)).sum():4d}件")
    print(f"0.8-0.9: {((final_predictions['pred_proba'] >= 0.8) & (final_predictions['pred_proba'] < 0.9)).sum():4d}件")
    print(f"0.9-1.0: {(final_predictions['pred_proba'] >= 0.9).sum():4d}件")
    
    # 予測確率の統計情報
    print(f"\n📊 予測確率の統計情報:")
    print(f"予測確率平均: {final_predictions['pred_proba'].mean():.4f}")
    print(f"予測確率中央値: {final_predictions['pred_proba'].median():.4f}")
    print(f"予測確率標準偏差: {final_predictions['pred_proba'].std():.4f}")
    print(f"予測確率の範囲: 最小={final_predictions['pred_proba'].min():.4f}, 最大={final_predictions['pred_proba'].max():.4f}")
    
    # 最終出力ファイル作成（予測確率をそのまま出力）
    submission = pd.DataFrame({
        'ID': final_predictions['ID'],  # test.csvの元のID（830001, 830002...）
        '予測確率': final_predictions['pred_proba']  # 0.0〜1.0の確率値
    })
    
    # CSVファイル保存
    output_file = base_dir + 'timeseries_baseline_predictions.csv'
    submission.to_csv(output_file, index=False, header=False)
    
    print(f"\n💾 予測結果を保存しました: {output_file}")
    print(f"ファイル形式: ID,予測確率 (0.0〜1.0)")
    print(f"総件数: {len(submission)}件")
    
    # ファイル内容確認
    print(f"\n📄 出力ファイルの先頭10行:")
    print(submission.head(10).to_string(index=False, header=False))
    
else:
    print("❌ テストデータの予測に失敗しました")

print("\n=== 時系列予測モデル構築完了 ===")
