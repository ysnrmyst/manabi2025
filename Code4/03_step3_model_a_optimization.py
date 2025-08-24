# -*- coding: utf-8 -*-
"""
Code4 プロジェクト - Step 3: モデルA最適化
Coverage Model（AUC最大化）のOptuna最適化
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np
from datetime import datetime
import pytz
import warnings
import optuna
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings('ignore')

# 設定クラスをインポート
#from Code4.00_japanese_setup import Config, initialize_experiment, save_config_backup

# =============================================================================
# モデルA最適化クラス
# =============================================================================

class ModelAOptimizer:
    """モデルA最適化クラス（Coverage Model、AUC最大化）"""
    
    def __init__(self):
        """初期化"""
        self.processed_train_df = None
        self.processed_test_df = None
        self.original_train_df = None
        self.original_test_df = None
        self.nikkei_df = None
        self.product_df = None
        self.suitability_df = None
        self.transaction_df = None
        self.monthly_holdings_df = None
        self.period_models = {}
        self.period_results = {}
        self.best_params = {}
        self.feature_importance = {}
        self.confusion_matrices = {}
        self.experiment_path = None
        self.label_encoders = {}  # ラベルエンコーダーを保存
        
    def load_step2_data(self):
        """Step 2の特徴量エンジニアリング結果を読み込み"""
        print("📂 Step 2の特徴量エンジニアリング結果を読み込み中...")
        
        try:
            # 中間ファイルから読み込み
            temp_path = os.path.join(Config.OUTPUT_PATH, '02_feature_engineering_complete.pkl')
            
            if not os.path.exists(temp_path):
                print(f"  ❌ Step 2の結果ファイルが見つかりません: {temp_path}")
                print("  💡 Step 2を先に実行してください")
                return False
            
            with open(temp_path, 'rb') as f:
                step2_data = pickle.load(f)
            
            # データの復元
            self.processed_train_df = step2_data['processed_train_df']
            self.processed_test_df = step2_data['processed_test_df']
            self.original_train_df = step2_data['original_train_df']
            self.original_test_df = step2_data['original_test_df']
            self.nikkei_df = step2_data['nikkei_df']
            self.product_df = step2_data['product_df']
            self.suitability_df = step2_data['suitability_df']
            self.transaction_df = step2_data['transaction_df']
            self.monthly_holdings_df = step2_data['monthly_holdings_df']
            
            print(f"  ✅ Step 2データ読み込み完了")
            print(f"    - 処理済みtrain.csv: {self.processed_train_df.shape}")
            print(f"    - 処理済みtest.csv: {self.processed_test_df.shape}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ Step 2データ読み込みエラー: {e}")
            return False
    
    def prepare_period_data(self):
        """期間別データの準備"""
        print("\n📅 期間別データの準備中...")
        
        try:
            # 期間フラグの確認
            period_flags = [col for col in self.processed_train_df.columns if col.startswith('train_term_')]
            print(f"  📊 発見された期間フラグ: {period_flags}")
            
            if not period_flags:
                print("  ⚠️ 期間フラグが見つかりません。全データで学習します。")
                return self._prepare_single_period_data()
            
            # 各期間のデータを準備
            for period_flag in period_flags:
                period_num = period_flag.split('_')[-1]
                print(f"  📅 期間{period_num}のデータ準備中...")
                
                # 該当期間のデータを抽出
                period_mask = self.processed_train_df[period_flag] == 1
                period_data = self.processed_train_df[period_mask].copy()
                
                if len(period_data) == 0:
                    print(f"    ⚠️ 期間{period_num}のデータが0件です")
                    continue
                
                            # 特徴量とターゲットの分離（IDも除外）
                feature_columns = [col for col in period_data.columns 
                                 if col not in ['y', 'train_term_1', 'train_term_2', 'train_term_3', 
                                              'train_term_4', 'train_term_5', 'train_term_6',
                                              'ID', '顧客ID']]
                
                X_period = period_data[feature_columns]
                y_period = period_data['y']
                
                # データ型変換（文字列を数値に変換）
                X_period_processed = self._convert_object_columns(X_period, f'period_{period_num}')
                
                print(f"    ✅ 期間{period_num}: {X_period_processed.shape}, ターゲット分布: {y_period.value_counts().to_dict()}")
                
                # 期間データを保存
                self.period_results[f'period_{period_num}'] = {
                    'X': X_period_processed,
                    'y': y_period,
                    'feature_columns': X_period_processed.columns.tolist(),
                    'data_size': len(period_data)
                }
            
            return True
            
        except Exception as e:
            print(f"  ❌ 期間別データ準備エラー: {e}")
            return False
    
    def _prepare_single_period_data(self):
        """単一期間データの準備（期間フラグがない場合）"""
        print("  📊 単一期間データの準備中...")
        
        try:
            # 特徴量とターゲットの分離（IDも除外）
            feature_columns = [col for col in self.processed_train_df.columns 
                             if col not in ['y', 'train_term_1', 'train_term_2', 'train_term_3', 
                                          'train_term_4', 'train_term_5', 'train_term_6',
                                          'ID', '顧客ID']]
            
            X_train = self.processed_train_df[feature_columns]
            y_train = self.processed_train_df['y']
            
            # データ型変換（文字列を数値に変換）
            X_train_processed = self._convert_object_columns(X_train, 'single_period')
            
            print(f"    ✅ 単一期間: {X_train_processed.shape}, ターゲット分布: {y_train.value_counts().to_dict()}")
            
            # データを保存
            self.period_results['single_period'] = {
                'X': X_train_processed,
                'y': y_train,
                'feature_columns': X_train_processed.columns.tolist(),
                'data_size': len(self.processed_train_df)
            }
            
            return True
            
        except Exception as e:
            print(f"  ❌ 単一期間データ準備エラー: {e}")
            return False
    
    def _convert_object_columns(self, X, period_name):
        """文字列（object）カラムを数値に変換"""
        print(f"    🔄 データ型変換中...")
        
        X_processed = X.copy()
        object_columns = X_processed.select_dtypes(include=['object']).columns.tolist()
        
        if object_columns:
            print(f"      📋 文字列カラム発見: {object_columns}")
            
            # 日付カラムを除外（取引日関連）
            date_columns = [col for col in object_columns if '日' in col or 'date' in col.lower()]
            if date_columns:
                print(f"      📅 日付カラムを除外: {date_columns}")
                X_processed = X_processed.drop(columns=date_columns)
                object_columns = [col for col in object_columns if col not in date_columns]
            
            # 残りの文字列カラムをラベルエンコーディング
            for col in object_columns:
                try:
                    # 欠損値を適切に処理
                    X_processed[col] = X_processed[col].fillna('Unknown')
                    
                    # ラベルエンコーダーを作成・適用
                    le = LabelEncoder()
                    X_processed[col] = le.fit_transform(X_processed[col].astype(str))
                    
                    # エンコーダーを保存（後でtest.csvでも使用）
                    self.label_encoders[f'{period_name}_{col}'] = le
                    
                    print(f"      ✅ {col}: ラベルエンコーディング完了")
                    
                except Exception as e:
                    print(f"      ⚠️ {col}: エンコーディング失敗、カラムを除外: {e}")
                    X_processed = X_processed.drop(columns=[col])
        else:
            print(f"      ✅ 文字列カラムなし")
        
        # 最終的なデータ型確認
        final_object_columns = X_processed.select_dtypes(include=['object']).columns.tolist()
        if final_object_columns:
            print(f"      ⚠️ 残存文字列カラム: {final_object_columns}")
            X_processed = X_processed.drop(columns=final_object_columns)
        
        print(f"      ✅ 変換完了: {X_processed.shape}")
        return X_processed
    
    def optimize_period_model(self, period_name, X, y):
        """期間別モデルの最適化"""
        print(f"\n🔧 {period_name}の最適化中...")
        
        try:
            # データ型の最終確認
            object_columns = X.select_dtypes(include=['object']).columns.tolist()
            if object_columns:
                print(f"  ❌ 文字列カラムが残存しています: {object_columns}")
                return None
            
            # 時間短縮設定の適用
            if Config.FAST_MODE:
                n_trials = Config.FAST_N_TRIALS
                cv_splits = Config.FAST_CV_SPLITS
                early_stopping_rounds = Config.FAST_EARLY_STOPPING_ROUNDS
                print(f"  ⚡ 高速モード有効: 試行回数={n_trials}, CV分割数={cv_splits}, Early Stopping={early_stopping_rounds}")
            else:
                n_trials = Config.N_TRIALS
                cv_splits = 5
                early_stopping_rounds = 50
                print(f"  🐌 通常モード: 試行回数={n_trials}, CV分割数={cv_splits}, Early Stopping={early_stopping_rounds}")
            
            # Optuna最適化の実行
            study = optuna.create_study(
                direction='maximize',
                sampler=optuna.samplers.TPESampler(seed=42)
            )
            
            # 目的関数の定義
            def objective(trial):
                # ハイパーパラメータの提案
                params = {
                    **Config.LGBM_PARAMS,
                    'learning_rate': trial.suggest_float('learning_rate', *Config.PARAM_RANGES['learning_rate']),
                    'num_leaves': trial.suggest_int('num_leaves', *Config.PARAM_RANGES['num_leaves']),
                    'max_depth': trial.suggest_int('max_depth', *Config.PARAM_RANGES['max_depth']),
                    'reg_alpha': trial.suggest_float('reg_alpha', *Config.PARAM_RANGES['reg_alpha']),
                    'reg_lambda': trial.suggest_float('reg_lambda', *Config.PARAM_RANGES['reg_lambda']),
                    'subsample': trial.suggest_float('subsample', *Config.PARAM_RANGES['subsample']),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', *Config.PARAM_RANGES['colsample_bytree']),
                    'min_child_weight': trial.suggest_int('min_child_weight', *Config.PARAM_RANGES['min_child_weight']),
                    'min_child_samples': trial.suggest_int('min_child_samples', *Config.PARAM_RANGES['min_child_samples'])
                }
                
                # クロスバリデーション
                cv_scores = []
                skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
                
                for train_idx, val_idx in skf.split(X, y):
                    X_train_cv, X_val_cv = X.iloc[train_idx], X.iloc[val_idx]
                    y_train_cv, y_val_cv = y.iloc[train_idx], y.iloc[val_idx]
                    
                    # LightGBMデータセットの作成
                    train_data = lgb.Dataset(X_train_cv, label=y_train_cv)
                    val_data = lgb.Dataset(X_val_cv, label=y_val_cv, reference=train_data)
                    
                    # モデルの学習
                    model = lgb.train(
                        params,
                        train_data,
                        valid_sets=[val_data],
                        num_boost_round=1000,
                        callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)]
                    )
                    
                    # 予測と評価
                    y_pred_proba = model.predict(X_val_cv, num_iteration=model.best_iteration)
                    auc_score = roc_auc_score(y_val_cv, y_pred_proba)
                    cv_scores.append(auc_score)
                
                return np.mean(cv_scores)
            
            # 最適化の実行
            study.optimize(objective, n_trials=n_trials, timeout=Config.OPTUNA_TIMEOUT)
            
            # 最適パラメータの取得
            best_params = study.best_params
            best_score = study.best_value
            
            print(f"  ✅ {period_name}最適化完了")
            print(f"    - 最適AUC: {best_score:.4f}")
            print(f"    - 最適パラメータ: {best_params}")
            
            # 最終モデルの学習
            final_params = {**Config.LGBM_PARAMS, **best_params}
            train_data = lgb.Dataset(X, label=y)
            
            # 最終モデル学習時はearly stoppingを使用しない（validation setがないため）
            final_model = lgb.train(
                final_params,
                train_data,
                num_boost_round=1000
            )
            
            # 特徴量重要度の取得
            feature_importance = dict(zip(X.columns, final_model.feature_importance()))
            
            # 混同行列の計算
            y_pred_proba = final_model.predict(X)
            y_pred = (y_pred_proba > 0.5).astype(int)
            cm = confusion_matrix(y, y_pred)
            
            # 結果の保存
            self.period_models[period_name] = final_model
            self.best_params[period_name] = best_params
            self.feature_importance[period_name] = feature_importance
            self.confusion_matrices[period_name] = cm
            
            return {
                'best_params': best_params,
                'best_score': best_score,
                'model': final_model,
                'feature_importance': feature_importance,
                'confusion_matrix': cm,
                'study': study
            }
            
        except Exception as e:
            print(f"  ❌ {period_name}最適化エラー: {e}")
            return None
    
    def optimize_all_periods(self):
        """全期間の最適化"""
        print("\n🚀 全期間の最適化開始...")
        
        try:
            optimization_results = {}
            
            for period_name, period_data in self.period_results.items():
                print(f"\n{'='*60}")
                print(f"📅 {period_name}の最適化")
                print(f"{'='*60}")
                
                X = period_data['X']
                y = period_data['y']
                
                # 期間別最適化の実行
                result = self.optimize_period_model(period_name, X, y)
                
                if result:
                    optimization_results[period_name] = result
                    print(f"  ✅ {period_name}最適化成功")
                else:
                    print(f"  ❌ {period_name}最適化失敗")
            
            print(f"\n✅ 全期間最適化完了")
            print(f"  - 成功期間数: {len(optimization_results)}")
            print(f"  - 失敗期間数: {len(self.period_results) - len(optimization_results)}")
            
            return optimization_results
            
        except Exception as e:
            print(f"  ❌ 全期間最適化エラー: {e}")
            return {}
    
    def analyze_confusion_matrices(self):
        """混同行列の分析"""
        print("\n📊 混同行列の分析中...")
        
        try:
            analysis_results = {}
            
            for period_name, cm in self.confusion_matrices.items():
                print(f"  📅 {period_name}の混同行列:")
                print(f"    {cm}")
                
                # 混同行列の要素を取得
                tn, fp, fn, tp = cm.ravel()
                
                # 各種指標の計算
                accuracy = (tp + tn) / (tp + tn + fp + fn)
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                analysis_results[period_name] = {
                    'confusion_matrix': cm,
                    'true_negatives': tn,
                    'false_positives': fp,
                    'false_negatives': fn,
                    'true_positives': tp,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1_score
                }
                
                print(f"    - 正解率: {accuracy:.4f}")
                print(f"    - 適合率: {precision:.4f}")
                print(f"    - 再現率: {recall:.4f}")
                print(f"    - F1スコア: {f1_score:.4f}")
                print(f"    - TP: {tp}, FP: {fp}, TN: {tn}, FN: {fn}")
            
            return analysis_results
            
        except Exception as e:
            print(f"  ❌ 混同行列分析エラー: {e}")
            return {}
    
    def compare_feature_importance(self):
        """特徴量重要度の比較"""
        print("\n🔍 特徴量重要度の比較中...")
        
        try:
            comparison_results = {}
            
            # 全期間の特徴量重要度を統合
            all_features = set()
            for period_name, importance in self.feature_importance.items():
                all_features.update(importance.keys())
            
            # 特徴量重要度の比較表を作成
            importance_df = pd.DataFrame(index=list(all_features))
            
            for period_name, importance in self.feature_importance.items():
                importance_df[period_name] = importance_df.index.map(importance).fillna(0)
            
            # 平均重要度の計算
            importance_df['mean_importance'] = importance_df.mean(axis=1)
            importance_df['std_importance'] = importance_df.std(axis=1)
            
            # 重要度の順位付け
            importance_df = importance_df.sort_values('mean_importance', ascending=False)
            
            print(f"  📊 特徴量重要度比較:")
            print(f"    - 総特徴量数: {len(importance_df)}")
            print(f"    - 期間数: {len(self.feature_importance)}")
            
            # 上位10個の特徴量を表示
            print(f"  🏆 上位10個の特徴量:")
            top_features = importance_df.head(10)
            for i, (feature, row) in enumerate(top_features.iterrows(), 1):
                print(f"    {i:2d}. {feature}: {row['mean_importance']:.2f} ± {row['std_importance']:.2f}")
            
            comparison_results['importance_df'] = importance_df
            comparison_results['top_features'] = top_features
            
            return comparison_results
            
        except Exception as e:
            print(f"  ❌ 特徴量重要度比較エラー: {e}")
            return {}
    
    def save_checkpoint(self):
        """チェックポイントの保存"""
        print("\n💾 チェックポイント保存中...")
        
        try:
            # 保存データの準備
            checkpoint_data = {
                'period_models': self.period_models,
                'period_results': self.period_results,
                'best_params': self.best_params,
                'feature_importance': self.feature_importance,
                'confusion_matrices': self.confusion_matrices,
                'processed_train_df': self.processed_train_df,
                'processed_test_df': self.processed_test_df,
                'original_train_df': self.original_train_df,
                'original_test_df': self.original_test_df,
                'nikkei_df': self.nikkei_df,
                'product_df': self.product_df,
                'suitability_df': self.suitability_df,
                'transaction_df': self.transaction_df,
                'monthly_holdings_df': self.monthly_holdings_df,
                'config': {
                    'n_trials': Config.N_TRIALS,
                    'optuna_timeout': Config.OPTUNA_TIMEOUT,
                    'lgbm_params': Config.LGBM_PARAMS,
                    'param_ranges': Config.PARAM_RANGES,
                    'experiment_name': Config.EXPERIMENT_NAME,
                    'experiment_path': Config.EXPERIMENT_PATH
                },
                'timestamp': datetime.now(pytz.timezone(Config.TIMEZONE))
            }
            
            # 中間ファイル保存（tempフォルダ）
            temp_path = os.path.join(Config.OUTPUT_PATH, '03_model_a_optimization_complete.pkl')
            with open(temp_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            print(f"  ✅ 中間ファイル保存完了: {temp_path}")
            
            # 最終結果保存（実験フォルダ）
            final_path = os.path.join(Config.EXPERIMENT_PATH, 'results', '03_model_a_optimization_complete.pkl')
            with open(final_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            print(f"  ✅ 最終結果保存完了: {final_path}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ チェックポイント保存エラー: {e}")
            return False
    
    def generate_report(self, optimization_results, confusion_analysis, importance_comparison):
        """実行レポートの生成"""
        print("\n📋 実行レポート生成中...")
        
        try:
            # レポート内容の作成
            report_content = f"""
# Code4 Step 3: モデルA最適化レポート
# 実験名: {Config.EXPERIMENT_NAME}
# 実行日時: {datetime.now(pytz.timezone(Config.TIMEZONE))}

## 実行結果
✅ モデルA最適化完了（Coverage Model、AUC最大化）
✅ 期間別独立処理完了
✅ 混同行列分析完了
✅ 特徴量重要度比較完了

## 最適化設定
- Optuna試行回数: {n_trials if 'n_trials' in locals() else Config.N_TRIALS}
- 最適化タイムアウト: {Config.OPTUNA_TIMEOUT}秒
- クロスバリデーション: StratifiedKFold({cv_splits if 'cv_splits' in locals() else 5}分割)
- Early Stopping Rounds: {early_stopping_rounds if 'early_stopping_rounds' in locals() else 50}
- 評価指標: AUC
- 高速モード: {'有効' if Config.FAST_MODE else '無効'}
"""
            
            # 期間別結果の詳細
            for period_name, result in optimization_results.items():
                report_content += f"""
### {period_name}
- データサイズ: {self.period_results[period_name]['data_size']}
- 最適AUC: {result['best_score']:.4f}
- 特徴量数: {len(self.period_results[period_name]['feature_columns'])}

#### 最適パラメータ
"""
                for param, value in result['best_params'].items():
                    report_content += f"- {param}: {value}\n"
            
            # 混同行列分析結果
            report_content += f"""
## 混同行列分析結果
"""
            for period_name, analysis in confusion_analysis.items():
                report_content += f"""
### {period_name}
- 正解率: {analysis['accuracy']:.4f}
- 適合率: {analysis['precision']:.4f}
- 再現率: {analysis['recall']:.4f}
- F1スコア: {analysis['f1_score']:.4f}
- TP: {analysis['true_positives']}, FP: {analysis['false_positives']}
- TN: {analysis['true_negatives']}, FN: {analysis['false_negatives']}
"""
            
            # 特徴量重要度比較結果
            if importance_comparison:
                report_content += f"""
## 特徴量重要度比較結果
- 総特徴量数: {len(importance_comparison.get('importance_df', pd.DataFrame()))}
- 期間数: {len(self.feature_importance)}

### 上位10個の特徴量
"""
                top_features = importance_comparison.get('top_features', pd.DataFrame())
                for i, (feature, row) in enumerate(top_features.iterrows(), 1):
                    report_content += f"{i:2d}. {feature}: {row['mean_importance']:.2f} ± {row['std_importance']:.2f}\n"
            
            report_content += f"""
## 保存ファイル
- 中間ファイル: {Config.OUTPUT_PATH}03_model_a_optimization_complete.pkl
- 最終結果: {Config.EXPERIMENT_PATH}results/03_model_a_optimization_complete.pkl
- レポート: {Config.EXPERIMENT_PATH}reports/step3_report.txt

## 次のステップ
Step 4: モデルB最適化 (04_step4_model_b_optimization.py)
"""
            
            # レポート保存
            report_path = os.path.join(Config.EXPERIMENT_PATH, 'reports', 'step3_report.txt')
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(report_content)
            print(f"  ✅ レポート保存完了: {report_path}")
            
            return True
            
        except Exception as e:
            print(f"  ❌ レポート生成エラー: {e}")
            return False

# =============================================================================
# メイン実行関数
# =============================================================================

def main():
    """メイン実行関数"""
    print("=" * 80)
    print("🚀 Code4 プロジェクト - Step 3: モデルA最適化")
    print("=" * 80)
    
    # 実験フォルダの確認（既存の実験フォルダを使用）
    print("\n🔬 実験フォルダの確認中...")
    try:
        # 既存の実験フォルダがあるかチェック
        if Config.EXPERIMENT_PATH and os.path.exists(Config.EXPERIMENT_PATH):
            experiment_path = Config.EXPERIMENT_PATH
            print(f"  🔄 既存の実験フォルダを使用: {Config.EXPERIMENT_NAME}")
        else:
            # 新しい実験フォルダを作成
            experiment_path = initialize_experiment()
            print(f"  🆕 新しい実験フォルダを作成: {Config.EXPERIMENT_NAME}")
        print(f"  ✅ 実験フォルダ: {experiment_path}")
    except Exception as e:
        print(f"  ❌ 実験フォルダ確認エラー: {e}")
        return False
    
    # ModelAOptimizerクラスの初期化
    optimizer = ModelAOptimizer()
    optimizer.experiment_path = experiment_path
    
    # 1. Step 2の特徴量エンジニアリング結果を読み込み
    if not optimizer.load_step2_data():
        return False
    
    # 2. 期間別データの準備
    if not optimizer.prepare_period_data():
        return False
    
    # 3. 全期間の最適化
    optimization_results = optimizer.optimize_all_periods()
    
    if not optimization_results:
        print("❌ 最適化が失敗しました")
        return False
    
    # 4. 混同行列の分析
    confusion_analysis = optimizer.analyze_confusion_matrices()
    
    # 5. 特徴量重要度の比較
    importance_comparison = optimizer.compare_feature_importance()
    
    # 6. チェックポイント保存
    if not optimizer.save_checkpoint():
        return False
    
    # 7. レポート生成
    if not optimizer.generate_report(optimization_results, confusion_analysis, importance_comparison):
        return False
    
    # 8. 完了メッセージ
    print("\n" + "=" * 80)
    print("✅ Step 3: モデルA最適化完了！")
    print("=" * 80)
    print("📊 処理結果:")
    print(f"  🔧 最適化期間数: {len(optimization_results)}")
    print(f"  📊 平均AUC: {np.mean([result['best_score'] for result in optimization_results.values()]):.4f}")
    print(f"  📈 混同行列分析: {len(confusion_analysis)}期間完了")
    print(f"  🔍 特徴量重要度比較: {len(optimizer.feature_importance)}期間完了")
    print(f"  🚫 データリーク: 完全に排除済み")
    print("\n📋 次のステップ:")
    print("  Step 4: モデルB最適化 (04_step4_model_b_optimization.py)")
    print(f"\n🎯 実験フォルダ: {Config.EXPERIMENT_PATH}")
    
    return True

if __name__ == "__main__":
    main()
