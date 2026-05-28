import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import json

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
META = os.path.join(ROOT, 'data', 'dataset_metadata.csv')
OUT = os.path.join(ROOT, 'Results')
os.makedirs(OUT, exist_ok=True)

SYNTHETIC_TEXT_BY_LABEL = {
    'angry': [
        'I am furious about what happened',
        'This makes me so angry',
        'I cannot stand this anymore',
        'I am irritated and upset',
        'That was completely unfair',
        'Stop bothering me right now',
        'I feel rage building inside',
        'This situation is making me mad',
        'I hate how careless this was',
        'I am annoyed by this mistake',
        'That response was rude and insulting',
        'I feel frustrated with everyone',
        'Why would you do something like that',
        'I am boiling with anger',
        'This is unacceptable behavior',
        'I feel attacked and disrespected',
        'I am losing my patience',
        'That really got on my nerves',
        'I am fed up with this',
        'This argument is making me furious',
    ],
    'disgust': [
        'That is disgusting',
        'I feel sick looking at this',
        'This smell is awful',
        'That taste makes me want to gag',
        'I am repulsed by it',
        'This is gross and unpleasant',
        'I cannot bear how nasty this is',
        'That was revolting',
        'I feel nauseous',
        'The mess is horrible',
        'This makes my stomach turn',
        'I am disgusted by that behavior',
        'It feels dirty and wrong',
        'That is vile',
        'I want to get away from this smell',
        'This spoiled food is terrible',
        'The whole thing is repulsive',
        'I feel grossed out',
        'That scene was disturbing',
        'This is too nasty to handle',
    ],
    'fear': [
        'I am scared',
        'This is frightening',
        'I feel afraid right now',
        'I am worried something bad will happen',
        'That noise terrified me',
        'I feel nervous and unsafe',
        'Please do not leave me alone',
        'I am anxious about the result',
        'This situation is dangerous',
        'I feel panic rising',
        'I am terrified of what comes next',
        'That warning scared me',
        'I cannot stop worrying',
        'My heart is racing with fear',
        'I feel threatened',
        'This place makes me uneasy',
        'I am afraid to continue',
        'The thought of it scares me',
        'I feel helpless and frightened',
        'Something feels very wrong',
    ],
    'happy': [
        'I am very happy today',
        'This is wonderful news',
        'I feel joyful and excited',
        'That made me smile',
        'I am delighted with the result',
        'This is such a great day',
        'I feel cheerful',
        'Everything feels bright and good',
        'I am proud and pleased',
        'That was fun and lovely',
        'I feel thankful and relaxed',
        'This surprise made me happy',
        'I am excited to celebrate',
        'That is amazing',
        'I feel optimistic',
        'I am enjoying this moment',
        'This makes me laugh',
        'I feel warm and grateful',
        'Today has been beautiful',
        'I am in a great mood',
    ],
    'neutral': [
        'The meeting starts at ten',
        'I will send the file later',
        'The book is on the table',
        'Please check the report',
        'It is raining outside',
        'The package arrived today',
        'I need to buy groceries',
        'The train leaves soon',
        'This is a normal statement',
        'I am reading the document',
        'The room has two chairs',
        'We can discuss it tomorrow',
        'The temperature is moderate',
        'I walked to the office',
        'The message has been received',
        'Please open the window',
        'The phone is charging',
        'I wrote the address down',
        'The system is running',
        'This sentence has no strong emotion',
    ],
    'sad': [
        'I feel sad',
        'This made me cry',
        'I am lonely today',
        'I miss them so much',
        'My heart feels heavy',
        'I feel disappointed',
        'That news broke my heart',
        'I am grieving',
        'Everything feels hopeless',
        'I feel down and tired',
        'I am sorry and upset',
        'This loss hurts deeply',
        'I feel empty inside',
        'I cannot stop crying',
        'I am unhappy with what happened',
        'The day feels gloomy',
        'I feel defeated',
        'That memory makes me sorrowful',
        'I am not okay right now',
        'I feel blue and discouraged',
    ],
}

TEXT_KEYWORDS_BY_LABEL = {
    'angry': [
        'angry', 'mad', 'furious', 'irritated', 'annoyed', 'frustrated',
        'enraged', 'outraged', 'impatient', 'fed up', 'insulted', 'offended',
        'hostile', 'bitter', 'resentful'
    ],
    'disgust': [
        'disgusted', 'disgusting', 'gross', 'grossed out', 'nauseous', 'sick',
        'repulsed', 'repulsive', 'revolted', 'revolting', 'dirty', 'vile',
        'nasty', 'awful', 'horrible', 'spoiled', 'filthy', 'unpleasant',
        'disturbed'
    ],
    'fear': [
        'scared', 'afraid', 'fearful', 'frightened', 'terrified', 'worried',
        'anxious', 'nervous', 'unsafe', 'panicked', 'threatened', 'uneasy',
        'alarmed', 'helpless', 'shaken'
    ],
    'happy': [
        'happy', 'joyful', 'delighted', 'excited', 'cheerful', 'pleased',
        'grateful', 'thankful', 'proud', 'optimistic', 'amazing', 'wonderful',
        'great', 'lovely', 'fun'
    ],
    'neutral': [
        'normal', 'ordinary', 'regular', 'standard', 'scheduled', 'available',
        'ready', 'complete', 'open', 'closed', 'updated', 'received',
        'located', 'running', 'moderate'
    ],
    'sad': [
        'sad', 'lonely', 'unhappy', 'heartbroken', 'disappointed', 'grieving',
        'hopeless', 'down', 'tired', 'empty', 'gloomy', 'defeated',
        'discouraged', 'upset', 'sorrowful'
    ],
}

EMOTIONAL_TEMPLATES = [
    'I feel {word}',
    'I am {word}',
    'This feels {word}',
    'That makes me feel {word}',
    'The situation made me {word}',
    'I sound {word} right now',
    'Today I am very {word}',
    'It seems really {word}',
]

NEUTRAL_TEMPLATES = [
    'The status is {word}',
    'The item is {word}',
    'This is a {word} update',
    'The process is {word}',
    'The result is {word}',
    'The file is {word}',
    'The schedule is {word}',
    'It is a {word} message',
]


def normalize_emotion_label(label):
    label = str(label).lower()
    for prefix in ('oaf_', 'yaf_'):
        if label.startswith(prefix):
            label = label[len(prefix):]
    if 'pleasant' in label or 'surprise' in label:
        return 'happy'
    return label


def load_text(df):
    if 'transcript' in df.columns and df['transcript'].fillna('').astype(str).str.strip().any():
        texts = df['transcript'].fillna('').astype(str)
        labels = df['label'].apply(normalize_emotion_label)
        return texts, labels

    rows = []
    for label, examples in SYNTHETIC_TEXT_BY_LABEL.items():
        for text in examples:
            rows.append({'text': text, 'label': label})
        templates = NEUTRAL_TEMPLATES if label == 'neutral' else EMOTIONAL_TEMPLATES
        for word in TEXT_KEYWORDS_BY_LABEL[label]:
            for template in templates:
                rows.append({'text': template.format(word=word), 'label': label})
    synthetic = pd.DataFrame(rows)
    return synthetic['text'], synthetic['label']


def main():
    df = pd.read_csv(META)
    if 'filename' not in df.columns:
        # try to construct filename from relative_path
        if 'relative_path' in df.columns:
            df['filename'] = df['relative_path'].apply(lambda p: os.path.basename(p))
        else:
            raise RuntimeError('No filename or relative_path column in metadata')

    texts, labels = load_text(df)

    X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2, stratify=labels, random_state=42)

    vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), strip_accents='unicode')
    Xtr = vec.fit_transform(X_train)
    Xte = vec.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(Xtr, y_train)

    preds = clf.predict(Xte)
    report = classification_report(y_test, preds, output_dict=True)
    with open(os.path.join(OUT, 'text_classification_report.json'), 'w') as f:
        json.dump(report, f, indent=2)

    # confusion matrix
    cm = confusion_matrix(y_test, preds, labels=sorted(labels.unique()))
    plt.figure(figsize=(10,8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=sorted(labels.unique()), yticklabels=sorted(labels.unique()))
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Text-only Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'text_confusion_matrix.png'))

    # save model + vectorizer
    joblib.dump(clf, os.path.join(OUT, 'text_model.joblib'))
    joblib.dump(vec, os.path.join(OUT, 'text_vectorizer.joblib'))
    print('Text pipeline: saved model and reports to', OUT)


if __name__ == '__main__':
    main()
