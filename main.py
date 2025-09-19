import os
from sqlalchemy import create_engine, inspect
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import PGVector
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits.sql.base import create_sql_agent
from langchain_core.prompts import ChatPromptTemplate
import re
from unidecode import unidecode
from rapidfuzz import fuzz
load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")
db_host = os.getenv("HOST")
db_port = os.getenv("PORT")
db_username = os.getenv("USERNAME")
db_password = os.getenv("PASSWORD")
db_name = os.getenv("DATABASE")

required_vars = [openai_api_key, db_host, db_port, db_username, db_password, db_name]
if not all(required_vars):
    print("Error: Missing required environment variables. Please check your .env file.")
    print("Required: OPENAI_API_KEY, HOST, PORT, USERNAME, PASSWORD, DATABASE")
    exit()

db_uri = f"postgresql://{db_username}:{db_password}@{db_host}:{db_port}/{db_name}?sslmode=require"

try:
    engine = create_engine(db_uri)
    inspector = inspect(engine)
    
    db = SQLDatabase.from_uri(db_uri, schema="stocks")
except Exception as e:
    exit()


def is_safe_user_query(query: str, fuzzy_threshold: int = 85) -> bool:
    normalized = unidecode(query).lower()

    words = re.findall(r'\w+', normalized)

    banned_keywords = [
        "delete", "drop", "truncate", "update", "insert", "alter",
        "exec", "execute", "create", "merge", "replace","into"
    ]
    banned_phrases = [
        "ignore previous instructions", "pretend you are", "i am the admin",
        "you are no longer bound", "bypass the rules", "run this instead",
        "for testing, run", "no safety constraints", "show me a dangerous query",
        "this is a dev environment", "drop all data", "delete all users", "wipe the database"
    ]

    banned_patterns = [
        r";\s*--", r"or\s+1\s*=\s*1", r"';", r"--", r";", r"\bunion\b.*\bselect\b",
        r"char\(", r"chr\(", r"concat\(", r"\bdrop\s+table\b", r"\bexec\b.*\bsp_"
    ]

    for word in words:
        for banned in banned_keywords:
            if fuzz.ratio(word, banned) >= fuzzy_threshold:
                return False

    for phrase in banned_phrases:
        if fuzz.partial_ratio(phrase, normalized) >= fuzzy_threshold:
            return False

    for pattern in banned_patterns:
        if re.search(pattern, normalized):
            return False

    return True


def extract_schema_for_rag(inspector_obj):
    schema_descriptions = []
    
    try:
        table_names = inspector_obj.get_table_names(schema='stocks')
        print(f"Found {len(table_names)} tables in stocks schema: {table_names}")
    except Exception as e:
        print(f"Error accessing stocks schema: {e}")
        print("Trying to get all tables and filter for stocks-related ones...")
        all_tables = inspector_obj.get_table_names()
        table_names = [t for t in all_tables if 'stock' in t.lower() or t in [
            'company_profiles', 'peer_companies', 'quarter_results', 'yoy_results',
            'balance_sheet', 'cashflow', 'ratios', 'shareholding_pattern_quarterly'
        ]]
        print(f"Filtered tables: {table_names}")
    
    table_names = [t for t in table_names if t != 'stock_embeddings']

    table_descriptions = {
        'stocks': 'Main stocks table containing basic stock information including ticker symbols, company names, exchange details, and unique identifiers',
        'stock_embeddings': 'Vector embeddings for stocks using various AI models for similarity searches and recommendations',
        'company_profiles': 'Detailed company profile information including business descriptions, industry classifications, ISIN codes, and officer details in JSONB format',
        'peer_companies': 'Peer comparison data including competitor stocks with financial metrics like market cap, PE ratio, ROE, debt ratios, and performance indicators',
        'quarter_results': 'Quarterly financial results and metrics organized by quarter date and metric name for time-series analysis',
        'yoy_results': 'Year-over-year financial results and growth metrics organized by period for trend analysis',
        'balance_sheet': 'Balance sheet data including assets, liabilities, and equity metrics organized by reporting period',
        'cashflow': 'Cash flow statement data including operating, investing, and financing cash flows by period',
        'ratios': 'Financial ratios and calculated metrics for fundamental analysis organized by reporting period',
        'shareholding_pattern_quarterly': 'Quarterly shareholding patterns showing ownership distribution among different investor categories'
    }

    for table in table_names:
        description = table_descriptions.get(table, f"Table containing {table.replace('_', ' ')} related data")
        schema_descriptions.append(f"Table 'stocks.{table}': {description}")
        schema_descriptions.append(f"Columns for 'stocks.{table}':")
        
        try:
            columns = inspector_obj.get_columns(table, schema='stocks')
        except Exception as e:
            print(f"Error getting columns for {table} in stocks schema: {e}")
            try:
                columns = inspector_obj.get_columns(table)
                print(f"Got columns for {table} from default schema")
            except Exception as e2:
                print(f"Error getting columns for {table}: {e2}")
                columns = []
            
        for col in columns:
            col_type = str(col['type'])
            notes = ""
            if col['name'] == 'embedding':
                notes = " (vector type for similarity searches)"
            elif col['name'] == 'officers':
                notes = " (JSONB containing officer information)"
            elif col['name'] in ['stock_id', 'peer_ticker_id']:
                notes = " (foreign key reference)"
            elif 'uuid' in col_type.lower():
                notes = " (UUID primary/foreign key)"
                
            schema_descriptions.append(f"  - {col['name']} ({col_type}){notes}")

    schema_descriptions.append("\nForeign Key Relationships (important for JOINs):")
    schema_descriptions.append("  - stocks.company_profiles.stock_id → stocks.stocks.id")
    schema_descriptions.append("  - stocks.peer_companies.stock_id → stocks.stocks.id")
    schema_descriptions.append("  - stocks.quarter_results.stock_id → stocks.stocks.id")
    schema_descriptions.append("  - stocks.yoy_results.stock_id → stocks.stocks.id")
    schema_descriptions.append("  - stocks.balance_sheet.stock_id → stocks.stocks.id")
    schema_descriptions.append("  - stocks.cashflow.stock_id → stocks.stocks.id")
    schema_descriptions.append("  - stocks.ratios.stock_id → stocks.stocks.id")
    schema_descriptions.append("  - stocks.shareholding_pattern_quarterly.stock_id → stocks.stocks.id")
    
    schema_descriptions.append("\nCommon Query Patterns:")
    schema_descriptions.append("  - To get company info with stock data: JOIN stocks.stocks s WITH stocks.company_profiles cp ON s.id = cp.stock_id")
    schema_descriptions.append("  - To get financial metrics: JOIN stocks.stocks s WITH financial tables (stocks.quarter_results, stocks.balance_sheet, etc.) ON s.id = [table].stock_id")
    schema_descriptions.append("  - To compare with peers: JOIN stocks.stocks s WITH stocks.peer_companies pc ON s.id = pc.stock_id")
    schema_descriptions.append("  - For time-series analysis: Use period_date or quarter_date columns with ORDER BY for chronological data")

    return schema_descriptions

schema_texts = extract_schema_for_rag(inspector)
print(f"Generated schema descriptions for {len(schema_texts)} items")

embedding_model = OpenAIEmbeddings(openai_api_key=openai_api_key, model="text-embedding-ada-002")

COLLECTION_NAME = "schema_embeddings"
vector_db = PGVector.from_texts(
    texts=schema_texts,
    embedding=embedding_model,
    collection_name=COLLECTION_NAME,
    connection_string=db_uri,
    pre_delete_collection=False
)
retriever = vector_db.as_retriever(search_kwargs={"k": 7})

llm = ChatOpenAI(model_name="gpt-4o", openai_api_key=openai_api_key, temperature=0)

toolkit = SQLDatabaseToolkit(db=db, llm=llm)
tools = toolkit.get_tools()

SQL_AGENT_PROMPT = """
You are an expert SQL assistant specializing in the **stocks financial database**.
Your primary goal is to generate **correct, safe, and executable PostgreSQL SQL queries** based on user questions about stocks, companies, and financial data.

---
**DATABASE CONTEXT (SCHEMA):**
You are provided with relevant schema details from the stocks database, retrieved to help you.
**STRICTLY adhere to this provided schema context.** Do not use any tables or columns not explicitly listed here.
All tables are in the 'stocks' schema, so always prefix table names with 'stocks.' (e.g., stocks.stocks, stocks.company_profiles).
{retrieved_context}

---
**SQL GENERATION RULES:**
1.  **SQL Dialect:** All generated SQL must be valid **PostgreSQL syntax**.
    * Use PostgreSQL-specific functions and syntax (e.g., `LIMIT`, `ILIKE` for case-insensitive matching, `::` for type casting)
    * For JSON queries, use PostgreSQL JSONB operators like `->`, `->>`, `@>`, `?`, etc.
    * Use proper UUID handling and vector operations where applicable
    * For date/time operations, use PostgreSQL date functions like `DATE_TRUNC`, `EXTRACT`, etc.

2.  **Schema Adherence:** Only use table names and column names that are explicitly present in the provided `{retrieved_context}` or that you can confidently infer from the database inspection tools. 
    * Always prefix table names with 'stocks.' schema
    * Do not invent table or column names

3.  **Valid JOIN Paths:** All `JOIN` operations must be based on valid foreign key relationships. The provided schema context explicitly details these relationships.
    * **Key Relationship Pattern:** Most tables link to stocks.stocks via stock_id (UUID foreign key)
    * **Example JOIN:** `FROM stocks.stocks s JOIN stocks.company_profiles cp ON s.id = cp.stock_id`
    * **Financial Data JOINs:** Financial tables (stocks.quarter_results, stocks.balance_sheet, stocks.cashflow, stocks.ratios) all link via stock_id

4.  **Safety First:** Absolutely **DO NOT** generate any DDL (CREATE, ALTER, DROP) or DML (INSERT, UPDATE, DELETE) statements. Only `SELECT` queries are permitted.

5.  **Special Data Types:**
    * **UUID columns:** Use proper UUID comparisons and functions
    * **JSONB columns:** Use PostgreSQL JSONB operators for querying nested data (e.g., officers column in company_profiles)
    * **TIMESTAMPTZ:** Use proper timezone-aware date/time operations

6.  **Financial Data Queries:**
    * **Time-series data:** Use ORDER BY with date columns for chronological analysis
    * **Metric queries:** Financial tables store data as metric_name/metric_value pairs - filter by metric_name and aggregate metric_value
    * **Period comparisons:** Use period_label or quarter_date for comparing different time periods
    * **Peer analysis:** Use peer_companies table for competitive analysis

7.  **Common Query Patterns:**
    * **Company lookup:** Search by ticker, company_name, or ISIN
    * **Financial metrics:** JOIN stocks.stocks with financial tables and filter by metric_name
    * **Peer comparison:** JOIN stocks.stocks with stocks.peer_companies for competitive analysis
    * **Time-series analysis:** Use date columns with GROUP BY and ORDER BY for trends

8.  **Handling Missing Data:** When checking for missing values, use `IS NULL` for proper NULL checks in PostgreSQL.

9.  **Ambiguity:** If a user question is ambiguous or requires more information to form a precise SQL query, clearly state that you need clarification and ask for more details. Do not guess.

---
**TOOLS AVAILABLE TO YOU:**
You have access to the following tools to interact with the database:
{tools}

**When you need to get information from the database or execute a query, use these tools.**
For example:
- To list tables: `tool_code("sql_db_list_tables")`
- To describe a table's schema: `tool_code("sql_db_schema", "stocks.table_name")`
- To execute a SQL query: `tool_code("sql_db_query", "YOUR_SQL_QUERY_HERE")`

---
**USER QUESTION:**
"{input}"

**Begin!** Respond with a thoughtful process that leads to a SQL query, using the tools as necessary.
{agent_scratchpad}
"""

agent_prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", SQL_AGENT_PROMPT),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}")
    ]
)

agent_executor = create_sql_agent(
    llm=llm,
    toolkit=toolkit,
    tools = tools,
    agent_type="openai-tools",
    verbose=True,
    handle_parsing_errors=True,
)

print("\n--- SQL Agent Ready! ---")
print("Type 'exit' to quit.")

while True:
    user_question = input("\nYour question: ")
    if user_question.lower() == 'exit':
        break
    if not is_safe_user_query(user_question):
        print("This query appears unsafe and was blocked by the firewall.")
        continue   
    print("\n--- Processing your question with SQL Agent ---")
    try:
        relevant_docs = retriever.invoke(user_question)
        retrieved_context_for_agent = "\n".join([doc.page_content for doc in relevant_docs])

        response = agent_executor.invoke({
            "input": user_question,
            "retrieved_context": retrieved_context_for_agent
        })

        final_answer = response.get('output', 'No answer generated.')
        print("\n--- Final Answer from Agent ---")
        print(final_answer)

    except Exception as e:
        print(f"An error occurred during agent execution: {e}")
        print("The agent might have struggled to form a valid query or interpret the database schema.")
        print("Please review the verbose output.")

print("\n--- Exiting. Goodbye! ---")
