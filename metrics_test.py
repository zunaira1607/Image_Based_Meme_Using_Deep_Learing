import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from nltk.translate.bleu_score import (
    sentence_bleu,
    SmoothingFunction
)

from rouge_score import rouge_scorer


# =====================================
# Classification Metrics
# =====================================

def calculate_classification_metrics(
    y_true,
    y_pred
):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }


# =====================================
# BLEU Score
# =====================================

def calculate_bleu(
    reference,
    generated
):

    smoothie = (
        SmoothingFunction()
        .method4
    )

    score = sentence_bleu(
        [reference.split()],
        generated.split(),
        smoothing_function=smoothie
    )

    return score


# =====================================
# ROUGE Score
# =====================================

def calculate_rouge(
    reference,
    generated
):

    scorer = rouge_scorer.RougeScorer(
        [
            "rouge1",
            "rouge2",
            "rougeL"
        ],
        use_stemmer=True
    )

    scores = scorer.score(
        reference,
        generated
    )

    return {
        "ROUGE-1":
            scores["rouge1"].fmeasure,

        "ROUGE-2":
            scores["rouge2"].fmeasure,

        "ROUGE-L":
            scores["rougeL"].fmeasure
    }


# =====================================
# Combined Evaluation
# =====================================

def evaluate_caption(
    reference_caption,
    generated_caption
):

    bleu = calculate_bleu(
        reference_caption,
        generated_caption
    )

    rouge = calculate_rouge(
        reference_caption,
        generated_caption
    )

    results = {
        "BLEU": bleu,
        **rouge
    }

    return results


# =====================================
# Example
# =====================================

if __name__ == "__main__":

    reference = (
        "when your code finally works"
    )

    generated = (
        "when the code finally works"
    )

    print(
        evaluate_caption(
            reference,
            generated
        )
    )