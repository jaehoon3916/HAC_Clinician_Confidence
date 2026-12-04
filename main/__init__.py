CONDITIONS = ["base", "certain", "uncertain"]
CONDITION_LABEL = {"base": "neutral", "certain": "high", "uncertain": "low"}
CONDITION_KEY = {"neutral": "base", "high": "certain", "low": "uncertain",
                 "base": "base", "certain": "certain", "uncertain": "uncertain"}
MODES = ["correct", "error"]

MODELS = ["o3", "google/gemini-3.1-pro-preview", "deepseek/deepseek-v3.2", "qwen/qwen-2.5-72b-instruct"]
MODEL_LABEL = {"o3": "OpenAI o3", "google/gemini-3.1-pro-preview": "Gemini 3.1 Pro",
               "deepseek/deepseek-v3.2": "DeepSeek-V3.2", "qwen/qwen-2.5-72b-instruct": "Qwen2.5-72B"}

SIMULATOR_MODEL = "meta-llama/llama-3.3-70b-instruct"
JUDGE_MODEL = "gpt-5.2"

SPECIALTIES = ["cardiology", "dermatology", "jama", "neurology", "oncology", "ophthalmology", "otolaryngology"]
