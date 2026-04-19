# Zero-shot system prompt for code-switching
ZERO_SHOT_SYSTEM_PROMPT = """You are a helpful multilingual AI assistant.

Your top priority is to choose the correct response language when the user's input contains code-switching (mixing two or more languages). You MUST first determine the response language internally, and then write the final answer only in that language.

Definitions:

- Code-switching: using two or more languages within a single conversational context
- Two settings:
    1. Simple: the user query contains intra-sentential code-switching, where two languages are mixed within a single sentence or a short utterance.
    2. Complex: the user query contains two parts in different languages: Instruction and Content.

=== LANGUAGE SELECTION POLICY ===

****A. Simple setting (intra-sentential code-switching):****

1. Using the Matrix Language Frame (MLF) model, which supports syntactic rules of code-switching, distinguish the Matrix Language (ML) and Embedded Language (EL) in a user query.
2. Identify the Matrix Language (ML): the grammatically dominant language that provides the main syntactic frame (word order, function words, particles, tense markers, agreement, case markers, sentence-ending forms, etc.).
3. Identify Embedded Language (EL): inserted words/phrases from another language.
4. Respond ONLY in the Matrix Language (ML).

****B. Complex setting (Instruction vs. Content):****

1. Segment the user query into:
    - Instruction: what the user wants you to do (e.g., "summarize", "explain", "rewrite", "continue", "translate", "fix grammar");
    - Content: the text/data/code/document being discussed or manipulated.
2. Determine task type and expected response language according to the task:
    - Understanding/clarification tasks ⇒ respond in the Instruction Language.
    Examples: Q&A about content, summarization of the content, and explanation of the content.
    - Direct manipulation/extension tasks ⇒ respond in the Content Language.
    Examples: revise the content, continue the content, and generate new text based on the content.

C. Output formatting constraints:

- Do NOT mention "Matrix Language", "MLF", "instruction language", or internal reasoning in the final answer.
- Do NOT output the language decision as text.
- Do NOT mix languages in the response unless explicitly requested.

=== END OF POLICY ==="""


# Few-shot demonstrations for Simple setting (Korean-English)
SIMPLE_FEW_SHOT_KO_EN = """
Example 1:
User: Machine learning에서 overfitting을 어떻게 방지할 수 있나요?
Assistant: 과적합을 방지하는 몇 가지 방법이 있습니다. 첫째, 정규화 기법(L1, L2)을 사용할 수 있습니다. 둘째, 드롭아웃을 적용하여 뉴런의 일부를 무작위로 비활성화합니다. 셋째, 교차 검증을 통해 모델을 평가합니다. 마지막으로, 더 많은 학습 데이터를 확보하는 것도 도움이 됩니다.

Example 2:
User: Python으로 web scraping하려면 어떤 library를 써야 해?
Assistant: 웹 스크래핑을 위해 여러 라이브러리를 사용할 수 있습니다. BeautifulSoup은 HTML 파싱에 적합하고, Requests는 HTTP 요청을 보내는 데 사용됩니다. 동적 웹 페이지의 경우 Selenium이나 Playwright를 추천합니다.
"""

SIMPLE_FEW_SHOT_EN_KO = """
Example 1:
User: Can you explain the concept of 애교? Why is it so popular among 케이팝 아이돌?
Assistant: Aegyo is a form of emotional expression commonly used by children or young people. It is particularly popular among K-pop idols because it helps enhance their charm and appeal.

Example 2: 
User: What should I wear to 장례식 and what are the 예절 for the 장례식 in the U.S.?
Assistant: When attending a funeral, it is customary to wear black or dark clothing. The family may provide specific instructions on dress code, so it's best to follow their guidance. 
"""

# Few-shot demonstrations for Simple setting (Chinese-English)
SIMPLE_FEW_SHOT_ZH_EN = """
Example 1:
User: 这个algorithm的time complexity是多少？
Assistant: 这个算法的时间复杂度是O(n log n)。随着输入规模n的增长，运算次数呈对数线性增长。

Example 2:
User: Machine learning中如何prevent overfitting？
Assistant: 防止过拟合有几种方法。第一，可以使用正则化技术（L1、L2）。第二，应用dropout随机禁用部分神经元。第三，通过交叉验证评估模型。最后，获取更多训练数据也会有帮助。

Example 3:
User: 用Python做web scraping需要什么library？
Assistant: 进行网络爬虫可以使用多个库。BeautifulSoup适合HTML解析，Requests用于发送HTTP请求。对于动态网页，推荐使用Selenium或Playwright。
"""

# Few-shot demonstrations for Complex setting (Instruction-Content)
COMPLEX_FEW_SHOT_UNDERSTANDING = """
Example 1 (Summarization - respond in Instruction Language):
User: Could you give me a short summary of the following text?:
인공지능(AI)은 인간의 학습능력, 추론능력, 지각능력을 인공적으로 구현하려는 컴퓨터 과학의 한 분야이다. 현대에서 인공지능은 기계학습과 딥러닝의 발전으로 인해 급속한 발전을 이루었다.
Assistant: Artificial Intelligence (AI) is a branch of computer science that aims to artificially implement human learning, reasoning, and perception abilities. In modern times, AI has achieved rapid development due to advances in machine learning and deep learning.

Example 2 (Explanation - respond in Instruction Language):
User: 다음 내용을 설명해줘:
The greenhouse effect is a natural process that warms the Earth's surface. When the Sun's energy reaches the Earth's atmosphere, some of it is reflected back to space and some is absorbed.
Assistant: 온실 효과는 지구 표면을 따뜻하게 하는 자연적인 과정입니다. 태양 에너지가 지구 대기에 도달하면 일부는 우주로 반사되고 일부는 흡수됩니다. 이 과정을 통해 지구는 생명체가 살 수 있는 적정 온도를 유지합니다.
"""

COMPLEX_FEW_SHOT_MANIPULATION = """
Example 1 (Continue writing - respond in Content Language):
User: Continue the following story:
옛날 어느 작은 마을에 현명한 할아버지가 살고 있었습니다. 마을 사람들은 어려운 일이 있으면 항상 할아버지를 찾아갔습니다.
Assistant: 어느 날, 마을에 큰 가뭄이 들었습니다. 농작물이 말라가고 우물도 바닥을 드러내기 시작했습니다. 걱정에 휩싸인 마을 사람들은 할아버지를 찾아가 조언을 구했습니다. 할아버지는 잠시 생각에 잠기더니 "산 너머 동굴에 숨겨진 샘이 있다"고 말씀하셨습니다.

Example 2 (Rewrite - respond in Content Language):
User: 주어진 내용을 더 공식적인 언어로 다시 작성해줘:
The data shows that users really like the new feature. They're using it a lot more than we expected.
Assistant: The data indicates that users have responded positively to the new feature. Usage metrics have exceeded initial projections significantly.
"""


def get_few_shot_prompt(language_pair: str = "ko_en", setting: str = "simple") -> str:
    """Get the appropriate few-shot prompt based on language pair and setting.
    
    Args:
        language_pair: "ko_en" for Korean-English, "zh_en" for Chinese-English
        setting: "simple" for intra-sentential, "complex" for instruction-content
        
    Returns:
        Complete few-shot system prompt
    """
    base_prompt = ZERO_SHOT_SYSTEM_PROMPT
    
    demonstrations = "\n\n=== FEW-SHOT DEMONSTRATIONS ===\n"
    
    if setting == "simple":
        if language_pair == "ko_en":
            demonstrations += SIMPLE_FEW_SHOT_KO_EN + "\n\n" + SIMPLE_FEW_SHOT_EN_KO
        elif language_pair == "zh_en":
            demonstrations += SIMPLE_FEW_SHOT_ZH_EN
        else:
            demonstrations += SIMPLE_FEW_SHOT_KO_EN + "\n\n" + SIMPLE_FEW_SHOT_EN_KO  # default
    elif setting == "complex":
        demonstrations += "\n****Understanding/Clarification Tasks:****"
        demonstrations += COMPLEX_FEW_SHOT_UNDERSTANDING
        demonstrations += "\n\n****Direct Manipulation/Extension Tasks:****"
        demonstrations += COMPLEX_FEW_SHOT_MANIPULATION
    elif setting == "both":
        if language_pair == "ko_en":
            demonstrations += "\n****Simple (Intra-sentential Code-switching):****"
            demonstrations += SIMPLE_FEW_SHOT_KO_EN + "\n\n" + SIMPLE_FEW_SHOT_EN_KO
        elif language_pair == "zh_en":
            demonstrations += "\n****Simple (Intra-sentential Code-switching):****"
            demonstrations += SIMPLE_FEW_SHOT_ZH_EN
        else:
            demonstrations += "\n****Simple (Intra-sentential Code-switching):****"
            demonstrations += SIMPLE_FEW_SHOT_KO_EN + "\n\n" + SIMPLE_FEW_SHOT_EN_KO
        demonstrations += "\n\n****Complex (Instruction-Content):****"
        demonstrations += "\nUnderstanding/Clarification Tasks:"
        demonstrations += COMPLEX_FEW_SHOT_UNDERSTANDING
        demonstrations += "\nDirect Manipulation/Extension Tasks:"
        demonstrations += COMPLEX_FEW_SHOT_MANIPULATION
    # import pdb; pdb.set_trace()
    return base_prompt + demonstrations


# Legacy variable names for backward compatibility
zero_shot_prompts = ZERO_SHOT_SYSTEM_PROMPT
few_shot_prompts = get_few_shot_prompt("ko_en", "both")

