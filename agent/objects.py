from pydantic import BaseModel,Field

class Answer(BaseModel):
    answer:str=Field(description="the answer that is needed for the user questions")
    conversation:bool=Field(description="This is an indicator to know if the converstion"\
                            "should still continue or no. if the agent has make the decision about the refund this should be false"\
                            "if the conversation still need more talk then it's ture ",default=True)

class PurchaseItem(BaseModel):
    name:str=Field(description="name of the item purchase")
