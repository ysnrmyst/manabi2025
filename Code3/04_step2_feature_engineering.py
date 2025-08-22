#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 2: 特徴量エンジニアリングとGoogle Drive保存
段階的実行フレームワーク - Step 2
"""

import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import japanize_matplotlib
from google.colab import drive

# 日本語表示設定
plt.rcParams['font.family'] = ['DejaVu Sans', 'Hiragino Sans', 'Yu Gothic', 'Meiryo', 'Takao', 'IPAexGothic', 'IPAPGothic', 'VL PGothic', 'Noto Sans CJK JP']
plt.rcParams['axes.unicode_minus'] = False

class Step2FeatureEngineer:
    """Step 2: 特徴量エンジニアリングクラス"""
    
    def __init__(self):
        self.base_path = "/content/drive/MyDrive/MDXQ"
        self.temp_path = "/content/drive/MyDrive/MDXQ/temp"
        self.train_df = None
        self.test_df = None
        self.enhanced_features = None
        
        print("=================================================================================")
        print("🔧 Step 2: 特徴量エンジニアリングとGoogle Drive保存")
        print("=================================================================================")
        print(f"🏠 ベースパス: {self.base_path}")
        print(f"📁 一時保存パス: {self.temp_path}")
    
    def check_step1_data(self):
        """Step 1データの確認"""
        
        step1_file = os.path.join(self.temp_path, "01_data_loaded.pkl")
        
        if not os.path.exists(step1_file):
            print(f"    ❌ Step 1データが見つかりません: {step1_file}")
            print("    🔄 Step 1を先に実行してください")
            return False
        
        print(f"    ✅ Step 1データを発見: {step1_file}")
        return True
    
    def load_step1_data(self):
        """Step 1データの読み込み"""
        
        print("\n📂 Step 1データ読み込み中...")
        
        try:
            step1_file = os.path.join(self.temp_path, "01_data_loaded.pkl")
            
            with open(step1_file, 'rb') as f:
                step1_data = pickle.load(f)
            
            self.train_df = step1_data['train_df']
            self.test_df = step1_data['test_df']
            
            print(f"    ✅ Step 1データ読み込み完了")
            print(f"    📊 読み込み内容:")
            print(f"      - 訓練データ: {self.train_df.shape}")
            if self.test_df is not None:
                print(f"      - テストデータ: {self.test_df.shape}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ Step 1データ読み込みエラー: {e}")
            return False
    
    def check_existing_features(self):
        """既存特徴量の確認"""
        
        step2_file = os.path.join(self.temp_path, "02_features_created.pkl")
        
        if os.path.exists(step2_file):
            print(f"    📂 既存のStep 2データを発見: {step2_file}")
            return True
        else:
            print(f"    ⚠️ 既存のStep 2データが見つかりません")
            return False
    
    def create_light_features(self):
        """軽量化特徴量エンジニアリング"""
        
        print("\n⚡ 軽量化特徴量エンジニアリング開始...")
        
        # ベースデータ統合
        if self.test_df is not None:
            base_data = pd.concat([self.train_df, self.test_df], ignore_index=True)
        else:
            base_data = self.train_df.copy()
        print(f"    📊 統合データ: {base_data.shape}")
        
        # 1. 基本特徴量（軽量化）
        enhanced_data = self._create_basic_features_light(base_data)
        print("    ✅ 基本特徴量作成完了")
        
        # 2. 市場環境特徴量（軽量化）
        enhanced_data = self._create_market_features_light(enhanced_data)
        print("    ✅ 市場環境特徴量作成完了")
        
        # 3. 顧客セグメント特徴量（軽量化）
        enhanced_data = self._create_segment_features_light(enhanced_data)
        print("    ✅ 顧客セグメント特徴量作成完了")
        
        # 4. 勢いベース特徴量（軽量化）
        enhanced_data = self._create_momentum_features_light(enhanced_data)
        print("    ✅ 勢いベース特徴量作成完了")
        
        self.enhanced_features = enhanced_data
        print(f"    ✅ 軽量化特徴量作成完了: {enhanced_data.shape}")
        
        return True
    
    def _create_basic_features_light(self, df):
        """軽量化版基本特徴量"""
        
        enhanced_df = df.copy()
        
        # 極値特徴量（主要なもののみ）
        for col in ['取得価額', '時価価額']:
            if col in enhanced_df.columns:
                q95 = enhanced_df[col].quantile(0.95)
                enhanced_df[f'{col}_高額'] = (enhanced_df[col] >= q95).astype(int)
        
        # 損益率
        enhanced_df['損益率'] = enhanced_df['評価損益'] / (enhanced_df['取得価額'] + 1)
        enhanced_df['高収益'] = (enhanced_df['損益率'] > 0.3).astype(int)
        enhanced_df['好収益'] = (enhanced_df['損益率'] > 0.15).astype(int)
        
        # 非線形変換（主要なもののみ）
        for col in ['取得価額', '時価価額']:
            if col in enhanced_df.columns:
                enhanced_df[f'{col}_log'] = np.log1p(enhanced_df[col])
        
        return enhanced_df
    
    def _create_market_features_light(self, df):
        """軽量化版市場環境特徴量"""
        
        enhanced_df = df.copy()
        
        if '損益率' in enhanced_df.columns:
            market_return = 0.02  # 仮定値
            enhanced_df['損益率_vs_市場'] = enhanced_df['損益率'] - market_return
            enhanced_df['市場アウトパフォーム'] = (enhanced_df['損益率'] > market_return).astype(int)
        
        return enhanced_df
    
    def _create_segment_features_light(self, df):
        """軽量化版顧客セグメント特徴量"""
        
        enhanced_df = df.copy()
        
        enhanced_df['資産規模_大'] = (enhanced_df['時価価額'] > enhanced_df['時価価額'].quantile(0.8)).astype(int)
        enhanced_df['資産規模_小'] = (enhanced_df['時価価額'] <= enhanced_df['時価価額'].quantile(0.4)).astype(int)
        
        enhanced_df['大資産_高収益'] = (enhanced_df['資産規模_大'] & (enhanced_df['損益率'] > 0.2)).astype(int)
        enhanced_df['小資産_高収益'] = (enhanced_df['資産規模_小'] & (enhanced_df['損益率'] > 0.2)).astype(int)
        
        return enhanced_df
    
    def _create_momentum_features_light(self, df):
        """軽量化版勢いベース特徴量"""
        
        enhanced_df = df.copy()
        
        # 資産成長率（簡略化）
        enhanced_df['資産成長率'] = enhanced_df['損益率'] * 0.8
        
        # 勢い指標（簡略化）
        enhanced_df['資産成長_勢い'] = np.where(
            enhanced_df['資産成長率'] > enhanced_df['資産成長率'].quantile(0.7), 1, 0
        )
        
        # 複合勢い指標（簡略化）
        enhanced_df['総合_勢い_スコア'] = enhanced_df['資産成長_勢い']
        
        # 中・小規模顧客向け勢い指標
        enhanced_df['中小規模_勢い'] = np.where(
            (enhanced_df['資産規模_小']) &
            (enhanced_df['総合_勢い_スコア'] > 0.5), 1, 0
        )
        
        return enhanced_df
    
    def select_light_features(self):
        """軽量化特徴量選択"""
        
        light_features = [
            '取得価額', '時価価額', '評価損益', '投資方針',
            '取得価額_高額', '時価価額_高額', '高収益', '好収益',
            '取得価額_log', '時価価額_log',
            '損益率_vs_市場', '市場アウトパフォーム',
            '資産規模_大', '資産規模_小',
            '大資産_高収益', '小資産_高収益',
            '資産成長率', '資産成長_勢い', '総合_勢い_スコア', '中小規模_勢い'
        ]
        
        available_features = [col for col in light_features 
                            if col in self.enhanced_features.columns]
        
        print(f"    🎯 軽量化特徴量: {len(available_features)}個")
        
        return available_features
    
    def save_step2_data(self):
        """Step 2データの保存"""
        
        print("\n💾 Step 2データ保存中...")
        
        try:
            # 特徴量選択
            selected_features = self.select_light_features()
            
            step2_data = {
                'enhanced_features': self.enhanced_features,
                'selected_features': selected_features,
                'train_df': self.train_df,
                'test_df': self.test_df,
                'step': 2,
                'description': '特徴量エンジニアリング完了'
            }
            
            step2_file = os.path.join(self.temp_path, "02_features_created.pkl")
            
            with open(step2_file, 'wb') as f:
                pickle.dump(step2_data, f)
            
            print(f"    ✅ Step 2データ保存完了: {step2_file}")
            print(f"    📊 保存内容:")
            print(f"      - 強化特徴量: {self.enhanced_features.shape}")
            print(f"      - 選択特徴量数: {len(selected_features)}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ保存エラー: {e}")
            return False
    
    def load_step2_data(self):
        """Step 2データの読み込み"""
        
        print("\n📂 Step 2データ読み込み中...")
        
        try:
            step2_file = os.path.join(self.temp_path, "02_features_created.pkl")
            
            if not os.path.exists(step2_file):
                print(f"    ❌ Step 2データファイルが見つかりません: {step2_file}")
                return False
            
            with open(step2_file, 'rb') as f:
                step2_data = pickle.load(f)
            
            self.enhanced_features = step2_data['enhanced_features']
            self.train_df = step2_data['train_df']
            self.test_df = step2_data['test_df']
            
            print(f"    ✅ Step 2データ読み込み完了")
            print(f"    📊 読み込み内容:")
            print(f"      - 強化特徴量: {self.enhanced_features.shape}")
            print(f"      - 選択特徴量数: {len(step2_data['selected_features'])}")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return False
    
    def execute_step2(self):
        """Step 2実行"""
        
        print("\n🚀 Step 2実行開始...")
        
        # Step 1データ確認
        if not self.check_step1_data():
            return False
        
        # 既存特徴量確認
        if self.check_existing_features():
            print("    🔄 既存特徴量を使用してStep 2をスキップ")
            return self.load_step2_data()
        
        # Step 1データ読み込み
        if not self.load_step1_data():
            return False
        
        # 特徴量エンジニアリング
        if not self.create_light_features():
            return False
        
        # データ保存
        if not self.save_step2_data():
            return False
        
        print("\n✅ Step 2完了！")
        return True
    
    def get_feature_summary(self):
        """特徴量サマリー取得"""
        
        if self.enhanced_features is None:
            print("    ❌ 特徴量が作成されていません")
            return None
        
        selected_features = self.select_light_features()
        
        summary = {
            'enhanced_shape': self.enhanced_features.shape,
            'selected_features_count': len(selected_features),
            'selected_features': selected_features,
            'feature_categories': {
                'basic': [col for col in selected_features if any(x in col for x in ['高額', '高収益', '好収益', '_log'])],
                'market': [col for col in selected_features if any(x in col for x in ['市場', 'vs_市場'])],
                'segment': [col for col in selected_features if any(x in col for x in ['資産規模', '大資産', '小資産'])],
                'momentum': [col for col in selected_features if any(x in col for x in ['成長', '勢い', 'スコア'])]
            }
        }
        
        print("\n📊 特徴量サマリー:")
        print(f"    強化特徴量: {summary['enhanced_shape']}")
        print(f"    選択特徴量数: {summary['selected_features_count']}")
        print(f"    基本特徴量: {len(summary['feature_categories']['basic'])}個")
        print(f"    市場環境特徴量: {len(summary['feature_categories']['market'])}個")
        print(f"    顧客セグメント特徴量: {len(summary['feature_categories']['segment'])}個")
        print(f"    勢いベース特徴量: {len(summary['feature_categories']['momentum'])}個")
        
        return summary

def main():
    """メイン実行関数"""
    
    # Step 2実行クラス初期化
    step2_engineer = Step2FeatureEngineer()
    
    # Step 2実行
    if step2_engineer.execute_step2():
        # 特徴量サマリー表示
        step2_engineer.get_feature_summary()
        
        print("\n=================================================================================")
        print("🎯 Step 2完了 - 次のステップに進む準備完了")
        print("=================================================================================")
        print("✅ 完了項目:")
        print("  ⚡ 軽量化特徴量エンジニアリング")
        print("  🎯 特徴量選択（20個）")
        print("  💾 Step 2データのGoogle Drive保存")
        print("\n🎯 次のステップ:")
        print("  🎯 Step 3: モデルA（カバレッジモデル）最適化")
    else:
        print("\n❌ Step 2実行失敗")

if __name__ == "__main__":
    main()
