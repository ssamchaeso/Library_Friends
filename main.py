import os
import getpass
import pandas as pd
import time
import logging

# LangChain 및 TQDM 라이브러리
# !pip install -U pandas langchain langchain-openai langchain-tavily tqdm
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from tqdm import tqdm

# --- 1. 로깅 설정 ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("book_categorization.log", mode='w', encoding='utf-8'),
        logging.StreamHandler()
    ]
)

# --- 2. API 키 설정 ---
if "OPENAI_API_KEY" not in os.environ:
    os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API 키를 입력하세요: ")
if "TAVILY_API_KEY" not in os.environ:
    os.environ["TAVILY_API_KEY"] = getpass.getpass("Tavily API 키를 입력하세요: ")

# --- 3. 데이터 불러오기 및 필터링 ---
try:
    logging.info("데이터 파일 로딩을 시작합니다...")
    df = pd.read_csv("daegu_2.28_lib_07.csv", encoding='cp949', low_memory=False)
    df.dropna(subset=['도서명', '대출건수', '주제분류번호'], inplace=True)

    df['주제분류번호'] = pd.to_numeric(df['주제분류번호'], errors='coerce')
    df.dropna(subset=['주제분류번호'], inplace=True)

    # 주제분류번호 300 이상으로 수정
    df_filtered = df[
        ((df['주제분류번호'] >= 300) & (df['주제분류번호'] < 700)) |
        ((df['주제분류번호'] >= 800) & (df['주제분류번호'] < 1000))
    ].copy()

    df_filtered['대출건수'] = pd.to_numeric(df_filtered['대출건수'], errors='coerce').astype('Int64')
    df_filtered.dropna(subset=['대출건수'], inplace=True)

    top_books = df_filtered.groupby('도서명')['대출건수'].sum().sort_values(ascending=False).head(100)
    top_books_df = top_books.reset_index()
    logging.info("데이터 로딩 및 필터링 완료. 인기 도서 TOP 100을 선정했습니다.")
    logging.info(f"분석 대상 상위 5개 도서:\n{top_books_df.head().to_string()}")

except FileNotFoundError:
    logging.error("⚠️ 오류: 'daegu_2.28_lib_07.csv' 파일을 찾을 수 없습니다.")
    top_books_df = None

# --- 4. AI 에이전트 설정 ---
if top_books_df is not None:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    tools = [TavilySearch(max_results=3)]

    # AI 에이전트의 최종 답변이 될 수 있는 유효한 카테고리 목록 정의
    valid_categories = ["문학", "역사", "과학", "수학", "자연", "예술", "교육", "기술"]

    # --- 프롬프트 수정 (한 번의 검색으로 최종 답변을 도출하도록 지시) ---
    prompt_template = """
    You are an expert Korean librarian AI agent. Your goal is to categorize books accurately.

    You have access to the following tools:
    {tools}

    Use the following format for your thought process and final answer.
    **IMPORTANT**: You MUST use this exact format. Do not deviate.

    Thought: You should always think about what to do.
    Action: The action to take, should be one of [{tool_names}].
    Action Input: The input to the action.
    Observation: The result of the action.
    Thought: Based on the Observation, I now know the final answer.
    Final Answer: [The final category name here, and nothing else. Choose from the list below.]

    # Available Categories (The Final Answer must be one of these):
    - 문학
    - 역사
    - 과학
    - 수학
    - 자연
    - 예술
    - 교육
    - 기술

    **IMPORTANT**: You must choose one of the categories listed above. Do not output a different category name.

    Begin!

    User Input: {input}
    Thought Process:
    {agent_scratchpad}
    """
    prompt = PromptTemplate.from_template(prompt_template).partial(
        tools=str(tools),
        tool_names=", ".join([t.name for t in tools])
    )

    # --- 5. 에이전트 생성 및 실행 ---
    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=2, # 최대 시도 횟수를 2로 변경
        max_execution_time=300
    )
    logging.info("OpenAI AI 에이전트가 준비되었습니다. 카테고리 분류를 시작합니다.")

    results = []
    for index, row in tqdm(top_books_df.iterrows(), total=len(top_books_df), desc="카테고리 분류 진행 중"):
        book_title = row['도서명']
        loan_count = row['대출건수']

        try:
            time.sleep(1)
            response = agent_executor.invoke({"input": f"{book_title} 책"})
            category = response['output']

            # 추가된 로직: AI 에이전트의 답변이 유효한 카테고리 목록에 없으면 '분류 실패'로 처리
            if category not in valid_categories:
                tqdm.write(f"⚠️ '{book_title}'에 대한 AI 답변이 유효하지 않습니다: '{category}'. '분류 실패'로 처리합니다.")
                category = "분류 실패"

        except Exception as e:
            tqdm.write(f"⚠️ '{book_title}' 분류 중 오류 발생: {e}")
            category = "분류 실패"

        results.append({
            '순위': index + 1,
            '도서명': book_title,
            '총 대출건수': loan_count,
            'AI 분류 카테고리': category
        })

        if (index + 1) % 10 == 0:
            temp_df = pd.DataFrame(results)
            temp_df.to_csv("categorization_results.csv", index=False, encoding='utf-8-sig')
            tqdm.write(f"--- 중간 결과 저장 완료 ({index + 1}/{len(top_books_df)}) ---")

    # --- 6. 최종 결과 출력 및 저장 ---
    final_df = pd.DataFrame(results)
    final_df.to_csv("categorization_results.csv", index=False, encoding='utf-8-sig')
    logging.info("모든 작업 완료. 최종 결과가 'categorization_results.csv' 파일에 저장되었습니다.")

    print("\n\n--- [ 🏆 최종 분석 결과 ] ---")
    print("인기 도서 TOP 100 목록 및 AI 자동 분류 결과입니다.")
    print(final_df.to_string())
