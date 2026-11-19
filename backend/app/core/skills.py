"""Curated skill vocabulary used to extract fine-grained skills from job text.

The dataset's own `job_skills.csv` only has 35 coarse categories ("IT", "Sales"), which is
too blunt for "you know Python and React". We extract skills by n-gram lookup over a
canonical-name → aliases map. Ambiguous short tokens (Go, R, C) only match unambiguous aliases.

Shared by ingestion (job side) and the agent (user side) so both normalise to the same names.
"""

from __future__ import annotations

import re
from functools import lru_cache

SKILLS: dict[str, list[str]] = {
    # --- programming languages ---
    "Python": ["python"],
    "Java": ["java"],
    "JavaScript": ["javascript", "ecmascript", "js"],
    "TypeScript": ["typescript"],
    "Go": ["golang", "go language", "go programming"],
    "Rust": ["rust"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "c sharp"],
    "Ruby": ["ruby"],
    "PHP": ["php"],
    "Kotlin": ["kotlin"],
    "Swift": ["swift"],
    "Scala": ["scala"],
    "R": ["r programming", "r language", "rstudio", "r studio"],
    "MATLAB": ["matlab"],
    "SQL": ["sql", "t-sql", "pl/sql", "tsql"],
    "Bash": ["bash", "shell scripting"],
    # --- web / frameworks ---
    "React": ["react", "react.js", "reactjs"],
    "Angular": ["angular", "angularjs"],
    "Vue": ["vue", "vue.js", "vuejs"],
    "Next.js": ["next.js", "nextjs"],
    "Node.js": ["node.js", "nodejs", "node"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi"],
    "Spring": ["spring boot", "spring framework", "springboot"],
    ".NET": [".net", "asp.net", "dotnet", ".net core"],
    "Ruby on Rails": ["ruby on rails", "rails"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3", "tailwind", "sass"],
    "GraphQL": ["graphql"],
    "REST APIs": ["rest api", "rest apis", "restful", "restful api"],
    "Microservices": ["microservices", "microservice"],
    # --- data / ML ---
    "Machine Learning": ["machine learning", "ml models", "ml engineering"],
    "Deep Learning": ["deep learning", "neural networks"],
    "NLP": ["nlp", "natural language processing"],
    "Computer Vision": ["computer vision"],
    "LLMs": ["llm", "llms", "large language models", "generative ai", "genai"],
    "PyTorch": ["pytorch"],
    "TensorFlow": ["tensorflow", "keras"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Spark": ["spark", "pyspark", "apache spark"],
    "Hadoop": ["hadoop"],
    "Kafka": ["kafka"],
    "Airflow": ["airflow"],
    "dbt": ["dbt"],
    "Snowflake": ["snowflake"],
    "Databricks": ["databricks"],
    "Data Analysis": ["data analysis", "data analytics", "data analyst"],
    "Data Engineering": ["data engineering", "etl", "data pipelines", "data pipeline"],
    "Data Visualization": ["data visualization", "data visualisation"],
    "Statistics": ["statistics", "statistical analysis", "statistical modeling"],
    "Tableau": ["tableau"],
    "Power BI": ["power bi", "powerbi"],
    "Looker": ["looker"],
    "Excel": ["excel", "microsoft excel", "ms excel", "spreadsheets"],
    # --- databases ---
    "PostgreSQL": ["postgresql", "postgres"],
    "MySQL": ["mysql"],
    "MongoDB": ["mongodb", "mongo"],
    "Redis": ["redis"],
    "Elasticsearch": ["elasticsearch", "opensearch"],
    "Oracle": ["oracle"],
    "SQL Server": ["sql server", "mssql"],
    "NoSQL": ["nosql"],
    "DynamoDB": ["dynamodb"],
    # --- cloud / devops ---
    "AWS": ["aws", "amazon web services", "ec2", "s3", "lambda"],
    "Azure": ["azure", "microsoft azure"],
    "GCP": ["gcp", "google cloud", "google cloud platform", "bigquery"],
    "Docker": ["docker", "containerization", "containerized"],
    "Kubernetes": ["kubernetes", "k8s", "eks", "aks", "gke"],
    "Terraform": ["terraform"],
    "Ansible": ["ansible"],
    "CI/CD": ["ci/cd", "cicd", "continuous integration", "jenkins", "github actions", "gitlab ci"],
    "Linux": ["linux", "unix"],
    "Git": ["git", "github", "gitlab", "version control"],
    "DevOps": ["devops"],
    "SRE": ["site reliability", "sre"],
    "Networking": ["networking", "tcp/ip", "network engineering", "cisco"],
    "Cybersecurity": [
        "cybersecurity",
        "cyber security",
        "information security",
        "infosec",
        "security operations",
    ],
    # --- mobile ---
    "iOS": ["ios"],
    "Android": ["android"],
    "React Native": ["react native"],
    "Flutter": ["flutter"],
    # --- engineering practice ---
    "System Design": ["system design", "distributed systems", "scalable systems"],
    "Agile": ["agile", "scrum", "kanban", "jira"],
    "Testing": [
        "unit testing",
        "test automation",
        "qa automation",
        "selenium",
        "pytest",
        "cypress",
    ],
    "Embedded Systems": ["embedded systems", "embedded software", "firmware"],
    "CAD": ["cad", "autocad", "solidworks", "revit"],
    # --- business / design / ops ---
    "Project Management": ["project management", "pmp", "project manager"],
    "Product Management": ["product management", "product manager", "product roadmap"],
    "Salesforce": ["salesforce", "sfdc"],
    "SAP": ["sap"],
    "CRM": ["crm", "hubspot"],
    "Sales": ["sales", "business development", "account management", "lead generation"],
    "Marketing": ["marketing", "digital marketing"],
    "SEO": ["seo", "search engine optimization"],
    "Content Writing": ["content writing", "copywriting", "content creation"],
    "Social Media": ["social media"],
    "Figma": ["figma"],
    "UI/UX Design": ["ui/ux", "ux design", "ui design", "user experience", "user interface design"],
    "Adobe Creative Suite": [
        "adobe creative suite",
        "adobe creative cloud",
        "photoshop",
        "illustrator",
        "indesign",
    ],
    "Customer Service": ["customer service", "customer support", "client service"],
    "Accounting": ["accounting", "bookkeeping", "accounts payable", "accounts receivable", "gaap"],
    "Financial Analysis": [
        "financial analysis",
        "financial modeling",
        "fp&a",
        "financial planning",
    ],
    "QuickBooks": ["quickbooks"],
    "Auditing": ["auditing", "audit"],
    "Supply Chain": ["supply chain", "logistics", "procurement", "inventory management"],
    "Operations": ["operations management"],
    "Human Resources": ["human resources", "recruiting", "talent acquisition", "hris"],
    "Nursing": ["nursing", "registered nurse", "rn", "lpn", "patient care"],
    "Healthcare": ["healthcare", "clinical", "ehr", "epic systems", "hipaa"],
    "Pharmacy": ["pharmacy", "pharmacist"],
    "Teaching": ["teaching", "curriculum", "classroom"],
    "Legal": ["paralegal", "litigation", "legal counsel"],
    "Compliance": ["regulatory compliance", "compliance"],
    "Construction": ["construction"],
    "Electrical": ["electrical", "electrician"],
    "Mechanical Engineering": ["mechanical engineering"],
    "Manufacturing": ["manufacturing", "lean manufacturing", "six sigma"],
    "Microsoft Office": [
        "microsoft office",
        "ms office",
        "powerpoint",
        "ms word",
        "microsoft word",
    ],
    "Communication": ["communication skills", "verbal communication", "written communication"],
    "Leadership": ["leadership", "team leadership", "people management"],
    "Driving": ["cdl", "commercial driver", "driver's license", "forklift"],
}


# Tokens keep inner + # . & / - so "c++", "c#", "node.js", "ci/cd", "fp&a" survive; trailing
# punctuation ("python,") is excluded by requiring the token to end in [a-z0-9+#].
_TOKEN_RE = re.compile(r"\.net\b|[a-z0-9][a-z0-9+#.&/'-]*[a-z0-9+#]|[a-z0-9]")
_MAX_NGRAM = 4


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        out.append(tok)
        # "sales/marketing" should also yield "sales" and "marketing".
        if "/" in tok and tok not in _alias_map():
            out.extend(p for p in tok.split("/") if p)
    return out


@lru_cache(maxsize=1)
def _alias_map() -> dict[str, str]:
    """alias (lower-case, space-joined tokens) → canonical skill."""
    mapping: dict[str, str] = {}
    for canonical, aliases in SKILLS.items():
        for alias in aliases:
            plain = alias.lower()
            key = " ".join(_TOKEN_RE.findall(plain))
            mapping.setdefault(key, canonical)
    return mapping


def extract_skills(text: str) -> list[str]:
    """Return canonical skill names found in `text`, in first-seen order.

    O(tokens x max_ngram) dict lookups (~1 ms for a 4k-char description), vs ~100 ms for one
    big regex alternation. Longest n-gram is tried first so "react native" beats "react".
    """
    if not text:
        return []
    amap = _alias_map()
    toks = _tokens(text)
    seen: dict[str, None] = {}
    i, n = 0, len(toks)
    while i < n:
        for size in range(min(_MAX_NGRAM, n - i), 0, -1):
            hit = amap.get(" ".join(toks[i : i + size]))
            if hit is not None:
                seen.setdefault(hit, None)
                i += size
                break
        else:
            i += 1
    return list(seen)


_CANONICAL_LOWER = {name.lower(): name for name in SKILLS}


def normalize_skill(raw: str) -> str:
    """Map a user-typed skill to its canonical name if we know it, else title-case it."""
    raw = raw.strip()
    found = extract_skills(raw)
    if found:
        return found[0]
    return _CANONICAL_LOWER.get(raw.lower(), raw)
