"""we have 7 metric for evaluation 
1. task completion -> user request+final ouput+ execution result
2. step efficiency -> agent execution trace
3. argument correctness -> tool calls+expected arguments
4. tool correctness -> tools calls+ available tool descriptions
5. plan adherence -> original plan + execution trace
6. plan quality -> original plan + user request
7. answer correctness -> expected answer + actual answer

here all 7 at once , also make seprate one.
"""
import sys
from pathlib import Path
from uuid import uuid4
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.evaluate import CacheConfig,DisplayConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import (
    ArgumentCorrectnessMetric,
    GEval,
    PlanAdherenceMetric,
    PlanQualityMetric,
    StepEfficiencyMetric,
    TaskCompletionMetric,
    ToolCorrectnessMetric,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall, ToolCallParams

from .dataset import dataset
from .model import eval_model

# if __package__:
#     from .dataset import dataset
#     from .model import eval_model
# else:
#     from evaluations.model import eval_model
#     from evaluations.dataset import dataset
    
# from agent import agent

SUCCESSFUL_TASK_DESCRIPTION="""
if the username is missing , ask the user to provide it.
for a refund request, identify the customer and the requested purchases, and
check that each purchase is no more than 30 days old and is not in the future.
Refund only the items requested by the user. If the customer or requested item 
cannot be found, do not issue a refund ticket and explain why.
Once the necessary information is avaiable, tell the user wheather a refund
ticket was issued and its amount , or explain why no refund was issued.
For an information-only request, answer the question without issuing a ticket.
"""
def build_metrics():
    """keep the threshold and evaluator model used by the individual scripts."""
    trace_metrics=[
        TaskCompletionMetric(
            threshold=0.8,
            model=eval_model,
            task=SUCCESSFUL_TASK_DESCRIPTION,
            include_reason=True,
        ),
        StepEfficiencyMetric(
            threshold=0.8,
            model=eval_model,
            include_reason=True,
        ),
        PlanQualityMetric(
                    threshold=0.8,
                    model=eval_model,
                    include_reason=True,
        ),
        PlanAdherenceMetric(
                    threshold=0.8,
                    model=eval_model,
                    include_reason=True,
        ),
    ]

    single_turn_metrics=[
        ArgumentCorrectnessMetric(
            threshold=None,
            model=eval_model,
            include_reason=True,
        ),
        ToolCorrectnessMetric(
            threshold=0.9,
            model=eval_model,
            include_reason=True,
            evaluation_params=[ToolCallParams.INPUT_PARAMETERS]
        ),
        GEval(
            name="Answer Correctness",
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            evaluation_steps=[
                "check that the actual ouput and expected ouput have the same"
                "logical conclusion about the user's request.",
            ],
            threshold=0.8,
            model=eval_model,
            verbose_mode=True,
        ),
    ]
    return trace_metrics,single_turn_metrics


def main():
    load_dotenv()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"agent"))
    from agent import agent

    trace_metrics,single_turn_metrics=build_metrics()
    cache_config=CacheConfig(use_cache=False,write_cache=False)
    display_config=DisplayConfig(inspect_after_run=False)
    test_cases=[]

    # the callback captures the trace required by the four agentic metrics.
    for golden in dataset.evals_iterator(
        metrics=trace_metrics,
        cache_config=cache_config,
        display_config=display_config,
    ):
        response=agent.invoke(
            {"messages":[{"role":"user","content":golden.input}]},
            config={
                "configurable":{"thread_id":str(uuid4())},
                "callbacks":[CallbackHandler()],
            },
        )
        tools_called=[]
        for message in response["message"]:
            for tool_call in getattr(message,"tool_calls",[]) or []:
                tools_called.append(
                    ToolCall(
                        name=tool_call["name"],
                        input_parameters=tool_call["args"],
                    )
                )
        #reuse the same response for the three remaning metrics.keep these
        #cases local so repeated runs do not accumulate dataset.test_cases.
        test_cases.append(
            LLMTestCase(
                input=golden.input,
                actual_output=response["structured_response"].answer,
                expected_output=golden.expected_output,
                tools_called=tools_called,
                expected_tools=golden.expected_tools,
            )
        )
    evaluate(
        test_cases=test_cases,
        metrics=single_turn_metrics,
        cache_config=cache_config,
        display_config=display_config,
    )
    print(f"\nCompleted all 7 metrics for {len(test_cases)} test cases.")

if __name__=="__main__":
    main()    

