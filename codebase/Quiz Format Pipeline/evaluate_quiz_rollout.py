#!/usr/bin/env python3
"""
Evaluate quiz format rollout to calculate accuracy.
Each row contains multiple questions (typically 5), and the model response
attempts to answer all of them.

Uses verl's math_verify.compute_score for robust answer comparison.
"""

import pandas as pd
import json
import sys
from pathlib import Path
import re

# Import verl's built-in MATH reward function
sys.path.insert(0, '/home/dmaheshwar22/verl')
from verl.utils.reward_score.math_verify import compute_score

def extract_answer(answer_text: str) -> str:
    """
    Extract the final numerical answer from GSM8K answer text.
    GSM8K answers end with #### followed by the final answer.
    """
    match = re.search(r'####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)', answer_text)
    if match:
        return match.group(1).replace(',', '')

    # Fallback: look for any number in the text
    numbers = re.findall(r'-?\d+(?:,\d{3})*(?:\.\d+)?', answer_text)
    if numbers:
        return numbers[-1].replace(',', '')

    return ""

_ANCHOR_RE_TEMPLATE = r'(?:Question\s*{n}\b|Q\.?\s*{n}\b)'


def find_question_anchors(response: str, num_questions: int) -> list | None:
    """Find start offsets of 'Question N' / 'QN' markers for N=1..num_questions,
    each required to appear strictly after the previous one. Returns None if any
    anchor is missing — caller should fall back to positional boxed-index
    matching (the original behavior of this file).
    """
    offsets = []
    search_from = 0
    for n in range(1, num_questions + 1):
        pat = re.compile(_ANCHOR_RE_TEMPLATE.format(n=n), re.IGNORECASE)
        m = pat.search(response, search_from)
        if m is None:
            return None
        offsets.append(m.start())
        search_from = m.end()
    return offsets


def extract_model_answer_from_boxed(response: str, question_num: int, anchors: list | None = None) -> str:
    """
    Extract the model's answer for a specific question from \boxed{} format.

    Args:
        response: Full model response
        question_num: Which question to extract (1-indexed)
        anchors: start offsets of 'Question N'/'QN' markers for every question
            in this response (see find_question_anchors), or None to fall back
            to whole-response positional matching (original behavior). When
            anchors are given, the LAST \\boxed{} within this question's own
            segment is used — this defends against mid-quiz retries (e.g. the
            model redoing Q1 before moving on) shifting every later question's
            answer by one, which the original positional-only matching cannot.

    Returns:
        The extracted numerical answer as a string, or empty string if not found
    """
    if not response:
        return ""

    boxed_pattern = r'\\boxed\{([^}]+)\}'

    if anchors is not None:
        seg_start = anchors[question_num - 1]
        seg_end = anchors[question_num] if question_num < len(anchors) else len(response)
        matches = re.findall(boxed_pattern, response[seg_start:seg_end])
        if not matches:
            return ""
        answer = matches[-1]
    else:
        # Fallback: question_num-th \boxed{} in the WHOLE response, purely
        # positional. Fragile to retries anywhere before question_num.
        matches = re.findall(boxed_pattern, response)
        if len(matches) < question_num:
            return ""
        answer = matches[question_num - 1]

    # Extract number from the boxed content
    numbers = re.findall(r'-?\d+(?:,\d{3})*(?:\.\d+)?', answer)
    if numbers:
        return numbers[0].replace(',', '')
    return answer.strip()

def evaluate_quiz_rollout(rollout_path: str, output_file: str = None):
    """
    Evaluate quiz format rollout using verl's compute_score.

    Args:
        rollout_path: Path to the rollout parquet file
        output_file: Optional path to save results JSON
    """
    print("=" * 70)
    print("GSM8K QUIZ ROLLOUT EVALUATION")
    print("=" * 70)
    print()

    # Load data
    print(f"Loading rollout from: {rollout_path}")
    df = pd.read_parquet(rollout_path)
    print(f"Total rows (quizzes): {len(df)}")
    print()

    # Statistics tracking
    total_quizzes = len(df)
    total_questions = 0
    total_correct = 0

    quiz_details = []

    # Process each quiz
    print("Evaluating quizzes...")
    for idx in range(len(df)):
        row = df.iloc[idx]

        # Get response (handle numpy arrays)
        responses = row['responses']
        response = ""
        if isinstance(responses, (list, pd.core.series.Series)) or hasattr(responses, '__len__'):
            if len(responses) > 0:
                response = str(responses[0])

        # Get ground truth answers from extra_info
        extra_info = row['extra_info']
        ground_truth_answers = extra_info.get('answers', [])
        num_questions = len(ground_truth_answers)
        total_questions += num_questions

        # If every question's "Question N"/"QN" marker is present and in
        # order, use anchor-scoped extraction (robust to mid-quiz retries).
        # Otherwise fall back to the original whole-response positional
        # matching, unchanged.
        anchors = find_question_anchors(response, num_questions)

        # Evaluate each question in the quiz
        correct_count = 0
        question_results = []

        for q_idx, gt_answer_text in enumerate(ground_truth_answers, 1):
            # Extract ground truth answer
            gt_answer = extract_answer(gt_answer_text)

            # Extract model's answer from \boxed{} format
            model_answer = extract_model_answer_from_boxed(response, q_idx, anchors)

            # Use verl's compute_score to compare
            # compute_score returns a float score (0.0 or 1.0 typically)
            score = 0.0
            if model_answer and gt_answer:
                try:
                    # Create a simple response with boxed answer for compute_score
                    model_response_formatted = f"\\boxed{{{model_answer}}}"
                    score = compute_score(model_response_formatted, gt_answer)
                except Exception as e:
                    # If compute_score fails, score stays 0
                    score = 0.0

            is_correct = score > 0.5

            if is_correct:
                correct_count += 1
                total_correct += 1

            question_results.append({
                'question_num': q_idx,
                'ground_truth': gt_answer,
                'model_answer': model_answer,
                'score': float(score),
                'correct': is_correct
            })

        # Store quiz details
        quiz_details.append({
            'quiz_index': idx,
            'num_questions': num_questions,
            'num_correct': correct_count,
            'accuracy': correct_count / num_questions if num_questions > 0 else 0.0,
            'questions': question_results
        })

        # Progress indicator
        if (idx + 1) % 50 == 0:
            print(f"  Processed {idx + 1}/{total_quizzes} quizzes...")

    print(f"  Processed {total_quizzes}/{total_quizzes} quizzes.")
    print()

    # Calculate overall statistics
    overall_accuracy = total_correct / total_questions if total_questions > 0 else 0.0
    avg_correct_per_quiz = total_correct / total_quizzes if total_quizzes > 0 else 0.0

    # Print results
    print("=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)
    print()
    print(f"Total Quizzes:           {total_quizzes}")
    print(f"Total Questions:         {total_questions}")
    print(f"Correct Answers:         {total_correct}")
    print(f"Wrong Answers:           {total_questions - total_correct}")
    print()
    print(f">>> OVERALL ACCURACY:    {overall_accuracy:.2%}")
    print(f"    Avg correct/quiz:    {avg_correct_per_quiz:.2f}")
    print()
    print("=" * 70)

    # Prepare results summary
    results = {
        'input_file': rollout_path,
        'reward_function': 'verl.utils.reward_score.math_verify.compute_score',
        'total_quizzes': total_quizzes,
        'total_questions': total_questions,
        'correct_answers': total_correct,
        'wrong_answers': total_questions - total_correct,
        'overall_accuracy': float(overall_accuracy),
        'avg_correct_per_quiz': float(avg_correct_per_quiz),
        'quiz_details': quiz_details
    }

    # Save results if output file specified
    if output_file:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"Results saved to: {output_file}")
        print()

    return results

def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        print("Usage: python evaluate_quiz_rollout.py <rollout.parquet> [output.json]")
        print()
        print("Example:")
        print("  python evaluate_quiz_rollout.py /path/to/rollout.parquet")
        print("  python evaluate_quiz_rollout.py /path/to/rollout.parquet results.json")
        sys.exit(1)

    rollout_path = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None

    if not Path(rollout_path).exists():
        print(f"Error: File not found: {rollout_path}")
        sys.exit(1)

    evaluate_quiz_rollout(rollout_path, output_file)

if __name__ == "__main__":
    main()
