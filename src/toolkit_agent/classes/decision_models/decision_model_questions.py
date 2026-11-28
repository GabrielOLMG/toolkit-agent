import yaml

from typing import Any

class DecisionModelQuestions:

    QUESTION_TYPE = {
        "noul" :"_validate_noul_question", 
        "score" :"_validate_score_question", 
        "choice": "_validate_choice_question"
    }

    def __init__(
        self, 
        questions_path: str | None = None, 
        questions: dict | None = None
    ) -> None:
        if questions_path:
            self.questions = self._load_questions_from_file(questions_path)
        elif questions:
            self._validate_questions(questions)        
            self.questions = questions  
        else:
            raise ValueError("Either questions_path or questions must be provided.")

    # ========== #
    # Load and validate questions input 
    # ========== #
    @staticmethod
    def _load_questions_from_file(
        path: str
    ) -> dict:
        with open(path, 'r') as file:
            return yaml.safe_load(file)

    def _validate_questions(
        self, 
        questions: dict
    ) -> bool:
        # TODO: Implement validation logic for questions structure and content
        return True

    # ========== #
    # Get questions 
    # ========== #
    def get_questions(
        self
    ) -> dict:
        results = {}

        for question_type in list(self.QUESTION_TYPE.keys()):
            results.update(
                self._get_questions_by_type(question_type)
            )
        return results
    
    def _get_questions_by_type(
        self, 
        question_type: str
    ) -> dict[str, Any]:
        if not self.questions.get(question_type):
            return {}
        
        questions = self.questions[question_type]
        typed_questions = {}

        for question_name, question_details in questions.items():
            typed_questions[question_name] = {
                "type": question_type,
                "instructions": question_details.get("instructions"),
                "criteria": question_details.get("criteria"),
            }

        return typed_questions

    # ========== #
    # Validate questions response 
    # ========== #
    def validate_answers(
        self, 
        response: Any
    ) -> dict[str, Any]:
        answers = response.answers 
        checks = {}

        for key, value in answers.items():
            checks[key] = self.validate_answer(key, value)

        return checks
    
    def validate_answer(
        self, 
        key, 
        value
    ) -> bool:
        answer_type = value.type
        original_questions_by_type = self.questions[answer_type]
        original_question = original_questions_by_type[key]

        if answer_type not in self.QUESTION_TYPE:
            raise ValueError(f"Unknown answer type: {answer_type}. Expected one of {list(self.QUESTION_TYPE.keys())}.")
        
        validate_function = getattr(self, self.QUESTION_TYPE[answer_type])

        return validate_function(original_question, value)

    def _validate_noul_question(
        self, 
        original_question, 
        value
    ) -> bool:
        at_least = original_question.get("at_least")

        if not isinstance(at_least, bool):
            raise ValueError(f"Invalid 'at_least' value for question: {original_question}. It should be a boolean.")
        
        min_probability = float(original_question.get("min_probability", 0.5))

        if not 0.5 <= min_probability <= 1.0:
            raise ValueError(f"Invalid 'min_probability' value for question: {original_question}. It should be between 0.5 and 1.0.")
        
        probability_true = float(value.noul)

        if not 0.0 <= probability_true <= 1.0:
            raise ValueError(f"Invalid 'noul' value in response: {value}. It should be between 0.0 and 1.0.")
        
        expected_probability = probability_true if at_least else 1 - probability_true

        checked = expected_probability > 0.5 and expected_probability >= min_probability

        return {
            "checked": checked,
            "model_response": probability_true,
            "expected": at_least,
        }
    
    def _validate_score_question(
        self, 
        original_question, 
        value
    ) -> bool:
        at_least = original_question.get("at_least")
        if not isinstance(at_least, (int, float)):
            raise ValueError(f"Invalid 'at_least' value for question: {original_question}. It should be a numeric value.")
        
        final_score = float(value.score)

        return {
            "checked": final_score >= at_least,
            "model_response": final_score,
            "expected": at_least,
        }
    
    def _validate_choice_question(
        self, 
        original_question, 
        value
    ) -> bool:
        at_least = original_question.get("at_least")
        if not isinstance(at_least, list):
            raise ValueError(f"Invalid 'at_least' value for question: {original_question}. It should be a list of expected choices.")
        
        final_choice = value.choice

        return {
            "checked": final_choice in at_least,
            "model_response": final_choice,
            "expected": at_least,
        }

    