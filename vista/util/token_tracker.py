import threading
import sys

class TokenTracker:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(TokenTracker, cls).__new__(cls)
                cls._instance.reset()
            return cls._instance
            
    def reset(self):
        self.text_input_tokens = 0
        self.vision_input_tokens = 0
        self.output_tokens = 0

    def add_text_tokens(self, input_tokens, output_tokens):
        # Guard the counter increments with the same lock as __new__;
        # None values returned by the LLM are treated as 0
        with TokenTracker._lock:
            self.text_input_tokens += input_tokens or 0
            self.output_tokens += output_tokens or 0
        self._print_log("text", input_tokens, output_tokens)

    def add_vision_tokens(self, input_tokens, output_tokens):
        # Guard the counter increments with the same lock as __new__;
        # None values returned by the LLM are treated as 0
        with TokenTracker._lock:
            self.vision_input_tokens += input_tokens or 0
            self.output_tokens += output_tokens or 0
        self._print_log("vision", input_tokens, output_tokens)

    def _print_log(self, req_type, inp, out):
        print(f"[INFO] Single-request model usage ({req_type}) - input: {inp} tokens | output: {out} tokens", file=sys.stderr)

    def report(self):
        total_input = self.text_input_tokens + self.vision_input_tokens
        total = total_input + self.output_tokens
        return (
            f"=== Aggregate Token Usage Report ===\n"
            f"  - Text input:     {self.text_input_tokens}\n"
            f"  - Vision input:   {self.vision_input_tokens}\n"
            f"  - Total input:    {total_input}\n"
            f"  - Output:         {self.output_tokens}\n"
            f"  - Total tokens:   {total}\n"
            f"================================="
        )

def get_tracker():
    return TokenTracker()