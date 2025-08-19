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
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
import lightgbm as lgb
import xgboost as xgb

# クラス不均衡対策ライブラリ
from imblearn.over_sampling import SMOTE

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
    
    print(f"    年末フラグ: {df['年末フラグ'].sum()}件 ({df['年末フラグ'].sum()/len(df)*100:.1f}%)")
    print(f"    投資規模_細分類: 平均={df['投資規模_細分類'].mean():.2f}")
    print(f"    損失フラグ: {df['損失フラグ'].sum()}件 ({df['損失フラグ'].sum()/len(df)*100:.1f}%)")
    print(f"    投資効率_複合: 平均={df['投資効率_複合'].mean():.4f}")
    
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

def train_and_evaluate_model(X_train, y_train, X_val, y_val, model_name="LightGBM"):
    """クラス不均衡対策付きモデルの学習と評価"""
    
    # クラス分布の確認
    print(f"    元のデータ分布: 0={sum(y_train==0)}件, 1={sum(y_train==1)}件")
    
    # SMOTEでオーバーサンプリング（比率を動的に調整）
    # 少数クラスの割合を確認して適切な比率を設定
    minority_ratio = sum(y_train == 1) / sum(y_train == 0)
    print(f"    少数クラス比率: {minority_ratio:.3f}")
    
    if minority_ratio < 0.3:
        # 少数クラスが30%未満の場合、40%まで増加（控えめに）
        sampling_strategy = 0.4
    elif minority_ratio < 0.4:
        # 少数クラスが40%未満の場合、50%まで増加（控えめに）
        sampling_strategy = 0.5
    else:
        # 少数クラスが40%以上の場合、60%まで増加（控えめに）
        sampling_strategy = 0.6
    
    print(f"    SMOTE比率設定: {sampling_strategy}")
    smote = SMOTE(sampling_strategy=sampling_strategy, random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    
    print(f"    SMOTE適用後: 0={sum(y_train_balanced==0)}件, 1={sum(y_train_balanced==1)}件")
    
    if model_name == "LightGBM":
        model = lgb.LGBMClassifier(
            objective='binary',
            metric='binary_logloss',
            # class_weight='balanced',  # クラス重みを無効化（SMOTEで十分）
            num_leaves=63,  # 葉の数を増加（表現力向上）
            learning_rate=0.1,  # 学習率を増加（学習速度向上）
            n_estimators=200,  # 木の数を増加（精度向上）
            verbose=-1,
            random_state=42
        )
    elif model_name == "RandomForest":
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            # class_weight='balanced',  # クラス重みを無効化（SMOTEで十分）
            random_state=42
        )
    elif model_name == "LogisticRegression":
        model = LogisticRegression(
            # class_weight='balanced',  # クラス重みを無効化（SMOTEで十分）
            random_state=42,
            max_iter=1000
        )
    elif model_name == "XGBoost":
        model = xgb.XGBClassifier(
            objective='binary:logistic',
            learning_rate=0.05,
            max_depth=6,
            n_estimators=100,
            # scale_pos_weight=4.0,  # 少数クラスの重みを無効化（SMOTEで十分）
            random_state=42
        )
    
    # バランスされたデータでモデル学習
    model.fit(X_train_balanced, y_train_balanced)
    
    # 検証データでの予測
    y_val_pred_proba = model.predict_proba(X_val)[:, 1]
    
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
        
        # より実用的な基準で閾値を選択
        # F1-Scoreを重視しつつ、最低限のRecallを保証
        if f1_score > best_f1 and recall >= 0.05:  # 最低限Recall 5%以上
            best_f1 = f1_score
            best_threshold = threshold
            best_metrics = {
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score
            }
            best_cm = cm_temp
        elif f1_score > best_f1 and precision >= 0.2:  # 最低限Precision 20%以上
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
    if best_metrics['recall'] >= 0.05:
        print(f"    ✅ 選択理由: Recall({best_metrics['recall']:.2f}) >= 0.05 の最高F1-Score")
    elif best_metrics['precision'] >= 0.2:
        print(f"    ⚠️  選択理由: Precision({best_metrics['precision']:.2f}) >= 0.2 の最高F1-Score")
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
        
        for i, (importance, idx) in enumerate(feature_importance_pairs[:10]):
            if idx < len(feature_columns):
                feature_name = feature_columns[idx]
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

# 特徴量定義（簡素化版）
feature_columns = [
    '住所コード', '投資方針', 'year', 'month',
    '損益率', '投資有無',
    '損益率_カテゴリ',
    '年末フラグ', '損失フラグ'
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
    
    # LightGBMは生データ、他のモデルはスケーリング後のデータを使用
    X_train_lightgbm = X_train
    X_val_lightgbm = X_val
    X_train_others = X_train_scaled_df
    X_val_others = X_val_scaled_df
    
    # 各モデルで学習・評価
    period_model_results = {}
    
    for model_name in models_to_train:
        try:
            print(f"\n    === {model_name} ===")
            
            # LightGBMは生データ、他のモデルはスケーリング後のデータを使用
            if model_name == "LightGBM":
                model, val_auc, metrics = train_and_evaluate_model(X_train_lightgbm, y_train, X_val_lightgbm, y_val, model_name)
            else:
                model, val_auc, metrics = train_and_evaluate_model(X_train_others, y_train, X_val_others, y_val, model_name)
            
            print(f"    {model_name}: AUC {val_auc:.4f}")
            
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
        
        # 予測確率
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
