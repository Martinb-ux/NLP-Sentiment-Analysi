# Sentiment Analysis Project


A powerful sentiment analysis system that classifies text as positive or negative with high accuracy using Natural Language Processing and Machine Learning.

### Features

- **Advanced Text Preprocessing**: 10-step pipeline for optimal text cleaning
- **High Accuracy**: Optimized Logistic Regression with TF-IDF features
- **Interactive Web App**: Beautiful Streamlit interface
- **Real-time Predictions**: Instant sentiment analysis
- **Batch Processing**: Analyze multiple texts at once
- **Comprehensive Metrics**: Detailed performance evaluation
- **Visual Analytics**: Interactive charts and graphs

### Installation


1. **Create Virtual Environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Usage

#### Run the Streamlit App

```bash
streamlit run app.py
```

The application will automatically:
- Download the Sentiment140 dataset (1.6M tweets)
- Preprocess the data
- Train the model
- Launch the interactive interface

#### Run the Data Exploration Script

```bash
python Data.py
```

This will:
- Load and explore the dataset
- Display statistics and visualizations
- Perform 80/20 train-test split
- Save visualizations

### Application Pages

1. **📊 Dataset Overview**
   - Dataset statistics
   - Text length analysis
   - Sentiment distribution
   - Sample texts

2. **🔍 Model Training & Evaluation**
   - Performance metrics
   - Confusion matrix
   - ROC curve
   - Classification report

3. **💬 Sentiment Prediction**
   - Single text analysis
   - Batch processing
   - Example predictions
   - Confidence scores

4. **📈 Performance Metrics**
   - Comprehensive metrics
   - Error analysis
   - Suitability assessment

### Project Structure

```
NLP/
├── app.py                          # Main Streamlit application
├── Data.py                         # Data exploration script
├── requirements.txt                # Python dependencies
├── PROJECT_DOCUMENTATION.md        # Comprehensive technical documentation
├── README.md                       # This file
└── .venv/                          # Virtual environment
```

### Requirements

- Python 3.8+
- 4GB RAM (8GB recommended)
- 2GB free disk space
- Internet connection (for dataset download)

### Technologies Used

- **Python**: Core language
- **NLTK**: Natural Language Processing
- **Scikit-learn**: Machine Learning
- **Streamlit**: Web application framework
- **Pandas**: Data manipulation
- **Plotly**: Interactive visualizations
- **BeautifulSoup**: HTML parsing

### Performance

- **Test Accuracy**: ~78%
- **Training Time**: ~5-10 minutes
- **Prediction Time**: <10ms per text
- **Dataset Size**: 1.6 million samples

### Documentation

For comprehensive technical documentation, see [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md), which includes:

- Problem statement
- Algorithm details
- Implementation specifics
- Results and analysis
- References

### Example Usage

**Positive Text**:
```
Input: "I absolutely love this product!"
Output: POSITIVE (Confidence: 96.3%)
```

**Negative Text**:
```
Input: "This is terrible and disappointing"
Output: NEGATIVE (Confidence: 91.2%)
```

### Troubleshooting

**NLTK Data Error**:
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
```

**Memory Issues**:
- Reduce dataset size in app.py (uncomment sampling line)
- Close other applications
- Use a machine with more RAM

### License

This project uses the Sentiment140 dataset, which is available under Creative Commons.

### Contact

For issues or questions, refer to the PROJECT_DOCUMENTATION.md file.

---

**Happy Analyzing!** 🎭
