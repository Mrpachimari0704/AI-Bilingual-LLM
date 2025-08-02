# Multi-task Transformer for Chinese-English Sentiment Analysis

A comprehensive sentiment analysis system that performs 12-class emotion classification with auxiliary tasks for intensity detection and language identification, featuring linguistic feature engineering and advanced visualization capabilities.

## 🎯 Project Overview

This project implements a multi-task learning approach for sentiment analysis that simultaneously:
- **Main Task**: Classifies text into 12 sentiment categories (6 Chinese + 6 English)
- **Auxiliary Tasks**: Predicts sentiment intensity levels and language types
- **Linguistic Features**: Incorporates character-level language type detection and intensity markers

## 📊 Key Features

### 🧠 Multi-task Learning Architecture
- **Primary Classification**: 12 sentiment classes with weighted focal loss for imbalanced data
- **Intensity Detection**: 3-level intensity classification (General/Medium/Strong)
- **Language Identification**: Automatic Chinese/English language detection
- **Feature Engineering**: Character-type encoding and intensity word recognition

### 🔍 Advanced Analysis Capabilities
- **Attention Visualization**: Heatmaps showing model attention patterns
- **t-SNE Embeddings**: 2D visualization of sentence representations
- **Ablation Studies**: Component importance analysis
- **Comprehensive Metrics**: Per-class precision, recall, F1-scores, and confusion matrices

### 📈 Training Insights
Our training process demonstrates rapid convergence with some interesting characteristics:

![Training Loss Curve](path/to/train_loss.png)

The loss curve shows:
- **Fast Initial Convergence**: Loss drops from 2.2 to near 0 within 50 epochs
- **Training Spike**: Notable loss peak around epoch 80-100 (likely learning rate adjustment)
- **Stable Convergence**: Final epochs maintain consistent low loss values

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/yourusername/sentiment-analysis
cd sentiment-analysis
pip install -r requirements.txt
```

### Dataset Preparation

```bash
# Ensure your data.csv follows this format:
# label,text
# 0,"我很开心今天的表现"
# 6,"I am extremely happy today"
```

### Training

```bash
# Train the full multi-task model
python train.py

# Train simplified transformer (single task)
python train2.py

# Generate data visualizations
python data.py
```

## 📁 File Structure

```
├── train.py              # Main multi-task training script
├── train2.py             # Simplified transformer implementation  
├── data.py               # Data exploration and visualization
├── data.csv              # Training dataset (598 samples)
├── requirements.txt      # Python dependencies
├── plots/                # Generated visualization outputs
└── figs/                 # Data analysis charts
```

## 🏷️ Label System

### Main Classification (12 Classes)
| Range | Language | Description |
|-------|----------|-------------|
| 0-5   | Chinese  | 中文情感类别 |
| 6-11  | English  | English sentiment categories |

### Auxiliary Tasks
- **Intensity Levels**: `label % 3` → 0=General, 1=Medium, 2=Strong
- **Language Type**: `0 if label < 6 else 1` → 0=Chinese, 1=English

## 🔧 Model Architecture

### Multi-task Transformer (train.py)
```python
# Core components
- Character-level embedding with linguistic features
- Multi-head self-attention with positional encoding
- Shared encoder with task-specific heads
- Focal loss for imbalanced classification
```

### Feature Engineering
```python
# Language type detection
def lang_type(ch):
    if '\u4e00' <= ch <= '\u9fff': return 1  # Chinese
    if ch.isalpha(): return 2                # Alphabet
    if ch.isdigit(): return 3                # Digit
    return 4                                 # Other

# Intensity markers
INTENSITY_SET = {"很", "超", "极", "贼", "太", "巨", "爆", "爽", "!", "！", "?"}
```

### Loss Function
```python
# Multi-task loss combination
total_loss = main_loss + 0.3 × intensity_loss + 0.3 × language_loss
```

## 📊 Model Performance

### Training Characteristics
- **Parameters**: ~2.1M parameters
- **Training Time**: 200 epochs with early convergence
- **Batch Size**: 32
- **Learning Rate**: 1e-3 with adaptive scheduling

### Evaluation Metrics
- **Accuracy**: Character-level and sentence-level evaluation
- **F1-Score**: Weighted average across all classes
- **Per-class Metrics**: Precision, recall, and F1 for each sentiment category
- **Auxiliary Task Performance**: Intensity and language classification accuracy

## 📈 Visualization Outputs

### Training Analysis (12 Charts)
1. **Training Loss Curve** - Convergence monitoring
2. **Validation F1 Score** - Performance tracking
3. **Confusion Matrix** - Classification accuracy visualization
4. **Per-class Metrics** - Detailed performance breakdown
5. **t-SNE Embeddings** - Sentence representation clustering
6. **Attention Heatmaps** - Model interpretability
7. **Ablation Results** - Component contribution analysis
8. **ROC Curves** - Binary classification performance
9. **Precision-Recall Curves** - Threshold optimization
10. **Learning Rate Schedule** - Training dynamics
11. **Gradient Norms** - Optimization stability
12. **Feature Importance** - Linguistic feature analysis

### Data Analysis (3 Charts)
- **Class Distribution** - Dataset balance visualization
- **Language Distribution** - Chinese/English ratio
- **Intensity Levels** - Sentiment strength distribution

## 🧪 Ablation Studies

The project includes comprehensive ablation experiments to evaluate component contributions:

```python
# Tested configurations
- NoLangEmb: Remove language type embeddings
- NoIntEmb: Remove intensity feature embeddings  
- NoMTL_Focal: Single-task without focal loss
```

## ⚙️ Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `MAX_LEN` | 128 | Maximum sequence length |
| `D_MODEL` | 256 | Model embedding dimension |
| `NUM_HEADS` | 4/8 | Multi-head attention heads |
| `NUM_LAYERS` | 4 | Transformer encoder layers |
| `DROPOUT` | 0.1 | Regularization rate |
| `BATCH_SIZE` | 32 | Training batch size |
| `EPOCHS` | 200 | Maximum training epochs |

## 🎯 Applications

### 🤖 AI Agent Integration
- **Conversational AI**: Enable agents to understand emotional context in user interactions
- **Customer Service Bots**: Detect frustration levels and escalate appropriately
- **Virtual Assistants**: Adapt responses based on user sentiment intensity
- **Content Moderation**: Automatically flag emotionally charged content across languages

### 🌐 Social Media & Community Management
- **Real-time Sentiment Monitoring**: Track brand mentions and public opinion
- **Crisis Detection**: Identify emerging negative sentiment trends
- **Engagement Optimization**: Tailor content based on audience emotional responses
- **Cross-platform Analytics**: Unified sentiment analysis across Chinese and English platforms

### 💼 Business Intelligence
- **Customer Feedback Analysis**: Process reviews and support tickets at scale
- **Market Research**: Understand consumer emotions toward products/services
- **Brand Monitoring**: Track sentiment evolution over time
- **Competitive Analysis**: Compare emotional responses to different brands

### 🎓 Research & Development
- **Human-AI Interaction**: Improve AI empathy and emotional intelligence
- **Comparative Linguistics**: Study cultural differences in emotional expression
- **Educational Technology**: Develop language learning tools with sentiment awareness
- **Psychological Research**: Analyze emotional patterns in multilingual text data

## 🔧 Troubleshooting

### Common Issues

**Memory Errors**
```bash
# Reduce batch size or sequence length
BATCH_SIZE = 16
MAX_LEN = 64
```

**Training Instability**
```bash
# Lower learning rate or add gradient clipping
LR = 5e-4
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

**Poor Convergence**
```bash
# Check data encoding and preprocessing
# Ensure proper character vocabulary building
# Verify label distribution balance
```

## 📚 Dependencies

```txt
torch>=1.9.0
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
tqdm>=4.62.0
```

## 🤝 Contributing

We welcome contributions in several areas:

- **Model Improvements**: Enhanced architectures or training strategies
- **Feature Engineering**: Additional linguistic features or embeddings
- **Visualization**: New analysis charts or interpretability tools
- **Documentation**: Usage examples and tutorials

### How to Contribute
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Transformer Architecture**: Based on "Attention Is All You Need" (Vaswani et al.)
- **Multi-task Learning**: Inspired by recent advances in joint learning
- **Chinese NLP**: Built upon character-level processing techniques
- **Visualization**: Enhanced with modern data science practices

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/yourusername/sentiment-analysis/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/sentiment-analysis/discussions)
- **Documentation**: [Project Wiki](https://github.com/yourusername/sentiment-analysis/wiki)

---

**Note**: This project demonstrates advanced NLP techniques including multi-task learning, linguistic feature engineering, and comprehensive model analysis. The training loss curve shows rapid convergence with occasional instability, which is typical for complex multi-task optimization scenarios.