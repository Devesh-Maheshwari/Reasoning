"""
Reward function for matched quiz evaluation.
Evaluates quizzes created from the exact same 1319 test questions as the base model.
"""

import re
from typing import List, Dict, Any

def extract_answer(answer_text: str) -> str:
    """
    Extract the final numerical answer from GSM8K answer text.

    Args:
        answer_text: The answer string from extra_info

    Returns:
        The final numerical answer as a string
    """
    # GSM8K answers end with #### followed by the final answer
    match = re.search(r'####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)', answer_text)
    if match:
        # Remove commas from numbers
        return match.group(1).replace(',', '')

    # Fallback: look for any number in the text
    numbers = re.findall(r'-?\d+(?:,\d{3})*(?:\.\d+)?', answer_text)
    if numbers:
        return numbers[-1].replace(',', '')

    return ""

def extract_model_answer(response: str, question_num: int) -> str:
    """
    Extract the model's answer for a specific question from the response.

    Args:
        response: The model's full response
        question_num: Which question to extract (1-indexed)

    Returns:
        The extracted answer as a string
    """
    # Look for answers in \boxed{} format
    # Pattern: find the question_num-th occurrence of \boxed{...}
    boxed_pattern = r'\\boxed\{([^}]+)\}'
    matches = re.findall(boxed_pattern, response)

    if len(matches) >= question_num:
        answer = matches[question_num - 1]
        # Extract just the number
        numbers = re.findall(r'-?\d+(?:,\d{3})*(?:\.\d+)?', answer)
        if numbers:
            return numbers[0].replace(',', '')

    # Fallback: try to find "Answer X:" or "Question X:" followed by a number
    patterns = [
        rf'(?:Answer|Question)\s*{question_num}[:\s]+.*?(-?\d+(?:,\d{3})*(?:\.\d+)?)',
        rf'Q{question_num}[:\s]+.*?(-?\d+(?:,\d{3})*(?:\.\d+)?)',
        rf'{question_num}\.\s*.*?\\boxed\{{([^}}]+)\}}',
    ]

    for pattern in patterns:
        match = re.search(pattern, response, re.IGNORECASE)
        if match:
            answer = match.group(1)
            numbers = re.findall(r'-?\d+(?:,\d{3})*(?:\.\d+)?', answer)
            if numbers:
                return numbers[0].replace(',', '')

    return ""

def compute_score(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Compute reward scores for matched quiz evaluation.

    Args:
        data: List of dictionaries containing:
            - responses: Model's response to the quiz
            - extra_info: Contains 'answers' list with ground truth answers

    Returns:
        List of dictionaries with reward scores added
    """
    results = []

    for item in data:
        response = item.get('responses', [''])[0] if isinstance(item.get('responses'), list) else item.get('responses', '')
        extra_info = item.get('extra_info', {})

        # Get ground truth answers
        ground_truth_answers = extra_info.get('answers', [])
        num_questions = len(ground_truth_answers)

        # Extract model's answers for each question
        correct_count = 0
        question_results = []

        for q_idx, gt_answer_text in enumerate(ground_truth_answers, 1):
            # Extract ground truth
            gt_answer = extract_answer(gt_answer_text)

            # Extract model's answer
            model_answer = extract_model_answer(response, q_idx)

            # Compare
            is_correct = (gt_answer == model_answer) if (gt_answer and model_answer) else False

            if is_correct:
                correct_count += 1

            question_results.append({
                'question_num': q_idx,
                'ground_truth': gt_answer,
                'model_answer': model_answer,
                'correct': is_correct
            })

        # Calculate quiz score
        # Reward = number of correct answers (0-5)
        reward = float(correct_count)

        # Calculate accuracy for this quiz
        accuracy = correct_count / num_questions if num_questions > 0 else 0.0

        # Add results
        result = item.copy()
        result['reward'] = reward
        result['num_correct'] = correct_count
        result['num_questions'] = num_questions
        result['accuracy'] = accuracy
        result['question_results'] = question_results

        results.append(result)

    return results
