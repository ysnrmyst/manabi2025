# -*- coding: utf-8 -*-
"""
04_勾配ブースティングベースラインモデル
テーマ3_"売れる相手"は誰だ？ - 金融業のAIマーケティング体験

目的:
- RandomForest vs LightGBM vs XGBoost の基本性能比較
- 35個の精鋭特徴量セットでの勾配ブースティング効果検証
- 基本的なクラス不均衡対策のみでのベースライン確立
- 次段階（Optuna最適化）への推奨モデル選定

実行環境: Google Colaboratory（CPU/GPU推奨）
前提: 03_baseline_model.pyで選択された35特徴量セットを使用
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
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, precision_recall_curve
)

# 勾配ブースティングライブラリ
try:
    import lightgbm as lgb
    print("✅ LightGBM インポート成功")
    LIGHTGBM_AVAILABLE = True
except ImportError:
    print("❌ LightGBM not available. Installing...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'lightgbm'])
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True

try:
    import xgboost as xgb
    print("✅ XGBoost インポート成功")
    XGBOOST_AVAILABLE = True
except ImportError:
    print("❌ XGBoost not available. Installing...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'xgboost'])
    import xgboost as xgb
    XGBOOST_AVAILABLE = True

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

print("=" * 80)
print("🚀 勾配ブースティングベースラインモデル比較分析 🎯")
print("=" * 80)

# =============================================================================
# 2. 03_baseline_model.pyの結果とデータを活用
# =============================================================================

def load_optimized_data():
    """03_baseline_model.pyで最適化されたデータと特徴量セットを読み込み"""
    
    print("\n📂 最適化済みデータの読み込み...")
    
    # 03_baseline_model.pyのメイン関数を実行して結果を取得
    import sys
    sys.path.append('/content/drive/MyDrive/MDXQ')
    
    try:
        # 03_baseline_model.pyから必要な関数をインポート
        from Code.baseline_model_03 import load_and_prepare_data, create_features, create_contextual_features
        
        print("    📋 03_baseline_model.pyの関数を活用...")
        
        # データ読み込み
        train_df, test_df = load_and_prepare_data()
        
        # 特徴量エンジニアリング
        train_df, feature_names = create_features(train_df)
        train_df, contextual_features = create_contextual_features(train_df)
        
        # データリーク除去
        exclude_columns = ['顧客ID', '基準年月', 'y', '基準年月_date'] + [f'train_term_{i}' for i in range(1, 7)]
        future_leak_columns = [col for col in train_df.columns if any(x in col for x in ['翌月', '翌々月'])]
        exclude_columns.extend(future_leak_columns)
        
        feature_names = [col for col in train_df.columns if col not in exclude_columns]
        
        print(f"    ✅ データ読み込み完了: {train_df.shape}")
        print(f"    📊 利用可能特徴量: {len(feature_names)}個")
        
        return train_df, feature_names
        
    except Exception as e:
        print(f"    ⚠️ インポートエラー: {e}")
        print("    📂 直接データ読み込みにフォールバック...")
        
        # フォールバック: 直接データ読み込み
        base_path = "/content/drive/MyDrive/MDXQ"
        train_df = pd.read_csv(f"{base_path}/train.csv", encoding='utf-8')
        
        # 簡易特徴量エンジニアリング
        basic_features = [
            '取得価額', '時価価額', '評価損益', '住所コード', '投資方針'
        ]
        feature_names = [col for col in basic_features if col in train_df.columns]
        
        return train_df, feature_names

def get_selected_features():
    """03_baseline_model.pyで選択された35個の精鋭特徴量セットを取得"""
    
    print("\n🎯 35個精鋭特徴量セットの定義...")
    
    # 03_baseline_model.pyの分析結果から選択された上位35特徴量
    selected_features = [
        # 超高効果量特徴量（効果量0.3+）
        '時価価額_対数', '無活動×投資規模', '取得価額_対数', '取得価額_対数調整',
        '投資有無', '投資活動_3ヶ月', '投資活動_6ヶ月',
        
        # 高効果量特徴量（効果量0.15+）
        '季節×投資頻度', '取得価額_処理済み', '時価価額_トレンド', '損益率_カテゴリ',
        '投資規模_細分類', '投資規模_カテゴリ',
        
        # 文脈特徴量（セグメント相対比較）
        '投資規模_合成_地域内相対位置', '取得価額_方針内偏差', '時価価額×履歴',
        '時価価額_方針内偏差', '投資頻度×パフォーマンス', '損益率_方針内偏差',
        '総合相対パフォーマンス',
        
        # ラグ・移動統計特徴量
        '取得価額_1ヶ月前', '損益率_1ヶ月前', '時価価額_1ヶ月前',
        '損益率_移動標準偏差_3ヶ月', '時価価額_移動平均_3ヶ月', '損益率_移動平均_3ヶ月',
        '取得価額_移動平均_3ヶ月', '損益率_移動平均_6ヶ月', '時価価額_移動平均_6ヶ月',
        
        # 交互作用・複合特徴量
        '経験×最近パフォーマンス', '前回経過×時価価額', '損益率×経験',
        '金額変化率×経験', '低時価価額×高経験フラグ',
        
        # 基本統計特徴量
        '時価価額_平均', '投資規模_合成'
    ]
    
    print(f"    📊 選択特徴量数: {len(selected_features)}個")
    print(f"    🎯 特徴量カテゴリ:")
    print(f"        超高効果量: 7個")
    print(f"        高効果量: 7個") 
    print(f"        文脈特徴量: 7個")
    print(f"        ラグ・移動統計: 9個")
    print(f"        交互作用: 5個")
    
    return selected_features

# =============================================================================
# 3. データ準備・前処理関数
# =============================================================================

def prepare_model_data(train_df, selected_features):
    """モデル学習用データの準備と前処理"""
    
    print("\n🔧 モデル学習用データ準備...")
    
    # 期間1のデータを抽出（03_baseline_model.pyと同じ設定）
    if 'train_term_1' in train_df.columns:
        period_data = train_df[train_df['train_term_1'] == 1].copy()
        print(f"    📅 期間1データ抽出: {len(period_data)}件")
    else:
        # フォールバック: 日付ベース分割
        train_df['基準年月_date'] = pd.to_datetime(train_df['基準年月'], format='%Y-%m')
        period_data = train_df[train_df['基準年月_date'] < '2022-03-01'].copy()
        print(f"    📅 日付ベースデータ抽出: {len(period_data)}件")
    
    # 8:2時系列分割
    period_data = period_data.sort_values('基準年月_date')
    split_point = int(len(period_data) * 0.8)
    
    train_data = period_data.iloc[:split_point]
    val_data = period_data.iloc[split_point:]
    
    print(f"    📊 8:2時系列分割:")
    print(f"        学習データ: {len(train_data)}件 (正例: {train_data['y'].sum()}件, {train_data['y'].mean():.3f})")
    print(f"        検証データ: {len(val_data)}件 (正例: {val_data['y'].sum()}件, {val_data['y'].mean():.3f})")
    
    # 選択特徴量が存在するかチェック
    available_features = [col for col in selected_features if col in train_data.columns]
    missing_features = [col for col in selected_features if col not in train_data.columns]
    
    if missing_features:
        print(f"    ⚠️ 不足特徴量: {len(missing_features)}個")
        for feat in missing_features[:5]:  # 最初の5個だけ表示
            print(f"        - {feat}")
        if len(missing_features) > 5:
            print(f"        ... 他{len(missing_features)-5}個")
    
    print(f"    ✅ 利用可能特徴量: {len(available_features)}個")
    
    # 特徴量とターゲットの分離
    X_train = train_data[available_features].copy()
    y_train = train_data['y'].copy()
    X_val = val_data[available_features].copy()
    y_val = val_data['y'].copy()
    
    # データクリーニング
    print("    🧹 データクリーニング...")
    
    # カテゴリカル変数の処理
    categorical_columns = X_train.select_dtypes(include=['object']).columns
    if len(categorical_columns) > 0:
        print(f"        🔤 カテゴリカル変数: {list(categorical_columns)}")
        
        for col in categorical_columns:
            le = LabelEncoder()
            combined_values = pd.concat([X_train[col].astype(str), X_val[col].astype(str)])
            le.fit(combined_values)
            X_train[col] = le.transform(X_train[col].astype(str))
            X_val[col] = le.transform(X_val[col].astype(str))
    
    # 数値変数のNaN/Inf処理
    numeric_columns = X_train.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        X_train[col] = X_train[col].replace([np.inf, -np.inf], np.nan).fillna(0)
        X_val[col] = X_val[col].replace([np.inf, -np.inf], np.nan).fillna(0)
    
    print(f"    ✅ データ準備完了:")
    print(f"        学習データ: {X_train.shape}")
    print(f"        検証データ: {X_val.shape}")
    print(f"        正例比率: 学習={y_train.mean():.3f}, 検証={y_val.mean():.3f}")
    
    return X_train, y_train, X_val, y_val, available_features

# =============================================================================
# 4. モデル学習・評価関数
# =============================================================================

def train_randomforest_baseline(X_train, y_train, X_val, y_val):
    """RandomForest ベースライン（03_baseline_model.pyと同設定）"""
    
    print("\n🌲 RandomForest ベースライン学習...")
    
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',
        class_weight=None,  # 重みづけなし
        random_state=42,
        n_jobs=-1
    )
    
    print("    🔄 学習中...")
    model.fit(X_train, y_train)
    
    # 予測と評価
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    y_pred = model.predict(X_val)
    
    metrics = calculate_metrics(y_val, y_pred, y_pred_proba, "RandomForest")
    
    return model, metrics

def train_lightgbm_baseline(X_train, y_train, X_val, y_val):
    """LightGBM ベースライン（基本的なクラス不均衡対策のみ）"""
    
    print("\n💡 LightGBM ベースライン学習...")
    
    if not LIGHTGBM_AVAILABLE:
        print("    ❌ LightGBM が利用できません")
        return None, None
    
    # LightGBMデータセット作成
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    # 基本パラメータ（クラス不均衡対策のみ）
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'max_depth': -1,
        'learning_rate': 0.1,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'min_child_samples': 20,
        'verbosity': -1,
        'random_state': 42,
        'is_unbalance': True,  # クラス不均衡対策
    }
    
    print("    🔄 学習中...")
    print(f"        パラメータ: is_unbalance=True")
    
    model = lgb.train(
        params,
        train_data,
        valid_sets=[val_data],
        num_boost_round=1000,
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=0)  # ログ出力を抑制
        ]
    )
    
    # 予測と評価
    y_pred_proba = model.predict(X_val, num_iteration=model.best_iteration)
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    metrics = calculate_metrics(y_val, y_pred, y_pred_proba, "LightGBM")
    
    return model, metrics

def train_xgboost_baseline(X_train, y_train, X_val, y_val):
    """XGBoost ベースライン（基本的なクラス不均衡対策のみ）"""
    
    print("\n🚀 XGBoost ベースライン学習...")
    
    if not XGBOOST_AVAILABLE:
        print("    ❌ XGBoost が利用できません")
        return None, None
    
    # クラス不均衡比率計算
    negative_count = sum(y_train == 0)
    positive_count = sum(y_train == 1)
    scale_pos_weight = negative_count / positive_count
    
    print(f"    ⚖️ クラス不均衡比率: {scale_pos_weight:.2f}")
    
    # 基本パラメータ（クラス不均衡対策のみ）
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'max_depth': 6,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_weight': 1,
        'scale_pos_weight': scale_pos_weight,  # クラス不均衡対策
        'random_state': 42,
        'verbosity': 0
    }
    
    # XGBoostデータセット作成
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    
    print("    🔄 学習中...")
    print(f"        パラメータ: scale_pos_weight={scale_pos_weight:.2f}")
    
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=1000,
        evals=[(dval, 'validation')],
        early_stopping_rounds=50,
        verbose_eval=False
    )
    
    # 予測と評価
    y_pred_proba = model.predict(dval, iteration_range=(0, model.best_iteration))
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    metrics = calculate_metrics(y_val, y_pred, y_pred_proba, "XGBoost")
    
    return model, metrics

def calculate_metrics(y_true, y_pred, y_pred_proba, model_name):
    """統一評価指標計算"""
    
    # 基本評価指標
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_pred_proba)
    
    # 混同行列
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # 確率分離度
    pos_probs = y_pred_proba[y_true == 1]
    neg_probs = y_pred_proba[y_true == 0]
    prob_separation = pos_probs.mean() - neg_probs.mean()
    
    # 結果表示
    print(f"\n    📊 {model_name} 結果:")
    print(f"    ┌─────────────┬─────────────┐")
    print(f"    │  予測\\実際   │     0      │     1      │")
    print(f"    ├─────────────┼─────────────┤")
    print(f"    │     0       │   {tn:8d} │   {fn:8d} │")
    print(f"    │     1       │   {fp:8d} │   {tp:8d} │")
    print(f"    └─────────────┴─────────────┘")
    print(f"    🎯 AUC:       {auc:.4f}")
    print(f"    📈 Accuracy:  {accuracy:.4f}")
    print(f"    🎯 Precision: {precision:.4f}")
    print(f"    📈 Recall:    {recall:.4f}")
    print(f"    🎯 F1-Score:  {f1:.4f}")
    print(f"    📊 確率分離度: {prob_separation:.4f}")
    
    return {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc': auc,
        'confusion_matrix': cm,
        'probability_separation': prob_separation,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }

# =============================================================================
# 5. 特徴量重要度分析関数
# =============================================================================

def analyze_feature_importance_comparison(models_dict, feature_names):
    """3モデル間の特徴量重要度比較分析"""
    
    print("\n📊 3モデル特徴量重要度比較分析...")
    
    importance_comparison = {}
    
    # 各モデルの特徴量重要度を取得
    for model_name, (model, metrics) in models_dict.items():
        if model is None:
            continue
            
        if model_name == "RandomForest":
            importance = model.feature_importances_
        elif model_name == "LightGBM":
            importance = model.feature_importance(importance_type='gain')
        elif model_name == "XGBoost":
            importance_dict = model.get_score(importance_type='gain')
            # XGBoostの特徴量名はf0, f1, ...の形式
            importance = np.zeros(len(feature_names))
            for i, feat in enumerate(feature_names):
                feat_key = f'f{i}'
                importance[i] = importance_dict.get(feat_key, 0)
        
        # 正規化（合計を1に）
        if importance.sum() > 0:
            importance = importance / importance.sum()
        
        importance_comparison[model_name] = importance
    
    # 比較表作成
    comparison_df = pd.DataFrame(importance_comparison, index=feature_names)
    comparison_df = comparison_df.sort_values(
        by=list(comparison_df.columns), 
        ascending=False
    )
    
    # TOP15特徴量表示
    print("\n    🏆 特徴量重要度 TOP 15比較:")
    print("    " + "="*100)
    print(f"    {'特徴量':30s} | {'RandomForest':>12s} | {'LightGBM':>12s} | {'XGBoost':>12s}")
    print("    " + "="*100)
    
    for i, (feature, row) in enumerate(comparison_df.head(15).iterrows()):
        rf_imp = row.get('RandomForest', 0)
        lgb_imp = row.get('LightGBM', 0)
        xgb_imp = row.get('XGBoost', 0)
        
        print(f"    {feature[:28]:30s} | {rf_imp:12.4f} | {lgb_imp:12.4f} | {xgb_imp:12.4f}")
    
    # 特徴量カテゴリ別分析
    print("\n    📋 特徴量カテゴリ別重要度分析:")
    
    categories = {
        '対数変換': [f for f in feature_names if '対数' in f],
        '文脈特徴量': [f for f in feature_names if any(x in f for x in ['方針内', '地域内', '規模内', '相対'])],
        '交互作用': [f for f in feature_names if '×' in f],
        'ラグ特徴量': [f for f in feature_names if any(x in f for x in ['1ヶ月前', '2ヶ月前'])],
        '移動統計': [f for f in feature_names if '移動' in f],
        '投資活動': [f for f in feature_names if '投資活動' in f or '投資有無' in f]
    }
    
    for category, features in categories.items():
        if features:
            category_importance = {}
            for model_name in importance_comparison.keys():
                cat_features = [f for f in features if f in feature_names]
                if cat_features:
                    cat_indices = [feature_names.index(f) for f in cat_features]
                    cat_imp = importance_comparison[model_name][cat_indices].sum()
                    category_importance[model_name] = cat_imp
            
            if category_importance:
                print(f"        {category}:")
                for model_name, imp in category_importance.items():
                    print(f"            {model_name}: {imp:.4f}")
    
    return comparison_df

# =============================================================================
# 6. 総合比較・推奨分析関数
# =============================================================================

def comprehensive_model_comparison(metrics_list):
    """3モデルの総合性能比較と推奨モデル選定"""
    
    print("\n" + "="*80)
    print("📈 総合モデル性能比較・推奨分析")
    print("="*80)
    
    # 性能比較表
    print(f"\n    {'指標':12s} | {'RandomForest':>12s} | {'LightGBM':>12s} | {'XGBoost':>12s} | {'最優秀':>10s}")
    print("    " + "-"*70)
    
    metrics_names = ['auc', 'f1_score', 'precision', 'recall', 'probability_separation']
    metric_labels = ['AUC', 'F1-Score', 'Precision', 'Recall', '確率分離度']
    
    best_models = {}
    
    for metric, label in zip(metrics_names, metric_labels):
        values = {}
        for metrics in metrics_list:
            if metrics is not None:
                values[metrics['model_name']] = metrics[metric]
        
        if values:
            best_model = max(values.keys(), key=lambda k: values[k])
            best_models[metric] = best_model
            
            rf_val = values.get('RandomForest', 0)
            lgb_val = values.get('LightGBM', 0)
            xgb_val = values.get('XGBoost', 0)
            
            print(f"    {label:12s} | {rf_val:12.4f} | {lgb_val:12.4f} | {xgb_val:12.4f} | {best_model:>10s}")
    
    # AUC改善度分析
    print(f"\n📊 RandomForest基準でのAUC改善度:")
    rf_auc = next((m['auc'] for m in metrics_list if m and m['model_name'] == 'RandomForest'), 0)
    
    for metrics in metrics_list:
        if metrics and metrics['model_name'] != 'RandomForest':
            improvement = metrics['auc'] - rf_auc
            improvement_pct = (improvement / rf_auc) * 100
            print(f"    {metrics['model_name']:12s}: {improvement:+.4f} ({improvement_pct:+.1f}%)")
    
    # 推奨モデル選定
    print(f"\n🎯 推奨モデル選定分析:")
    
    # AUC最優先での推奨
    auc_values = {m['model_name']: m['auc'] for m in metrics_list if m}
    if auc_values:
        recommended_model = max(auc_values.keys(), key=lambda k: auc_values[k])
        best_auc = max(auc_values.values())
        
        print(f"    🏆 AUC最優先推奨モデル: {recommended_model}")
        print(f"        最高AUC: {best_auc:.4f}")
        
        # 推奨理由の詳細分析
        recommended_metrics = next(m for m in metrics_list if m and m['model_name'] == recommended_model)
        
        print(f"\n    📋 推奨理由分析:")
        print(f"        ✅ AUC: {recommended_metrics['auc']:.4f} (最高)")
        print(f"        📊 F1-Score: {recommended_metrics['f1_score']:.4f}")
        print(f"        🎯 確率分離度: {recommended_metrics['probability_separation']:.4f}")
        
        # Phase2への移行判定
        auc_improvement_threshold = 0.01  # 1%改善
        rf_auc = auc_values.get('RandomForest', 0)
        
        if best_auc > rf_auc + auc_improvement_threshold:
            print(f"\n    🚀 Phase2移行推奨: ✅")
            print(f"        理由: AUC改善 {best_auc - rf_auc:+.4f} >= 閾値 {auc_improvement_threshold}")
            print(f"        次ステップ: 05_optuna_hyperparameter_tuning.py で {recommended_model} を最適化")
        else:
            print(f"\n    ⚠️ Phase2移行要検討")
            print(f"        理由: AUC改善 {best_auc - rf_auc:+.4f} < 閾値 {auc_improvement_threshold}")
            print(f"        推奨: 特徴量エンジニアリング追加を検討")
    
    return recommended_model, best_auc

# =============================================================================
# 7. メイン実行関数
# =============================================================================

def main():
    """メイン実行関数"""
    
    print("\n" + "="*80)
    print("🚀 勾配ブースティングベースライン比較分析開始")
    print("="*80)
    
    # 1. データ読み込みと特徴量セット取得
    try:
        train_df, all_features = load_optimized_data()
        selected_features = get_selected_features()
    except Exception as e:
        print(f"❌ データ読み込みエラー: {e}")
        return None
    
    # 2. モデル学習用データ準備
    X_train, y_train, X_val, y_val, available_features = prepare_model_data(
        train_df, selected_features
    )
    
    print(f"\n📊 最終学習設定:")
    print(f"    学習データ: {X_train.shape[0]}件")
    print(f"    検証データ: {X_val.shape[0]}件")
    print(f"    使用特徴量: {len(available_features)}個")
    print(f"    正例比率: 学習={y_train.mean():.3f}, 検証={y_val.mean():.3f}")
    
    # 3. 3モデル並行学習
    print("\n" + "="*80)
    print("🎯 3モデル並行ベースライン学習")
    print("="*80)
    
    models_results = {}
    metrics_list = []
    
    # RandomForest
    try:
        rf_model, rf_metrics = train_randomforest_baseline(X_train, y_train, X_val, y_val)
        models_results['RandomForest'] = (rf_model, rf_metrics)
        metrics_list.append(rf_metrics)
    except Exception as e:
        print(f"❌ RandomForest エラー: {e}")
        models_results['RandomForest'] = (None, None)
        metrics_list.append(None)
    
    # LightGBM
    try:
        lgb_model, lgb_metrics = train_lightgbm_baseline(X_train, y_train, X_val, y_val)
        models_results['LightGBM'] = (lgb_model, lgb_metrics)
        metrics_list.append(lgb_metrics)
    except Exception as e:
        print(f"❌ LightGBM エラー: {e}")
        models_results['LightGBM'] = (None, None)
        metrics_list.append(None)
    
    # XGBoost
    try:
        xgb_model, xgb_metrics = train_xgboost_baseline(X_train, y_train, X_val, y_val)
        models_results['XGBoost'] = (xgb_model, xgb_metrics)
        metrics_list.append(xgb_metrics)
    except Exception as e:
        print(f"❌ XGBoost エラー: {e}")
        models_results['XGBoost'] = (None, None)
        metrics_list.append(None)
    
    # 4. 特徴量重要度比較分析
    print("\n" + "="*80)
    print("📊 特徴量重要度比較分析")
    print("="*80)
    
    try:
        importance_comparison = analyze_feature_importance_comparison(models_results, available_features)
    except Exception as e:
        print(f"❌ 特徴量重要度分析エラー: {e}")
        importance_comparison = None
    
    # 5. 総合比較と推奨分析
    recommended_model, best_auc = comprehensive_model_comparison(metrics_list)
    
    # 6. 最終サマリー
    print("\n" + "="*80)
    print("📋 Phase1完了サマリー")
    print("="*80)
    
    print(f"\n🎯 ベースライン比較結果:")
    for metrics in metrics_list:
        if metrics:
            print(f"    {metrics['model_name']:12s}: AUC {metrics['auc']:.4f}, F1 {metrics['f1_score']:.4f}")
    
    print(f"\n🏆 推奨モデル: {recommended_model}")
    print(f"    最高AUC: {best_auc:.4f}")
    
    # Phase2への移行判定
    rf_auc = next((m['auc'] for m in metrics_list if m and m['model_name'] == 'RandomForest'), 0)
    auc_improvement = best_auc - rf_auc
    
    if auc_improvement >= 0.01:
        print(f"\n✅ Phase2移行推奨")
        print(f"    AUC改善: {auc_improvement:+.4f}")
        print(f"    次ステップ: 05_optuna_hyperparameter_tuning.py")
        phase2_recommendation = "proceed"
    else:
        print(f"\n⚠️ Phase2移行要検討")
        print(f"    AUC改善: {auc_improvement:+.4f}")
        print(f"    推奨: 特徴量追加または別アプローチ検討")
        phase2_recommendation = "reconsider"
    
    print(f"\n🎯 次のアクション:")
    if phase2_recommendation == "proceed":
        print("    1. 05_optuna_hyperparameter_tuning.py でハイパーパラメータ最適化")
        print("    2. AUC 0.62+ を目標とした最適化実行")
    else:
        print("    1. 特徴量エンジニアリング追加検討")
        print("    2. 他のアプローチ（アンサンブル等）検討")
    
    print("\n✅ Phase1 勾配ブースティングベースライン比較完了！")
    
    return {
        'models': models_results,
        'metrics': metrics_list,
        'recommended_model': recommended_model,
        'best_auc': best_auc,
        'phase2_recommendation': phase2_recommendation,
        'importance_comparison': importance_comparison,
        'available_features': available_features
    }

# =============================================================================
# 8. 実行
# =============================================================================

if __name__ == "__main__":
    # メモリ最適化
    gc.collect()
    
    # メイン実行
    results = main()
    
    # メモリクリーンアップ
    gc.collect()
    
    print(f"\n🎉 勾配ブースティングベースライン比較完了！")
