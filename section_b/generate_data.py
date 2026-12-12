import argparse
import json
import random
from pathlib import Path


COMPANIES = (
    "Aarav Health", "Agni Robotics", "Ankur Agritech", "Bhoomi Foods", "BlueKite Tech",
    "Chai & Code", "Cobalt Commerce", "Dhwani Media", "Dosa Dash", "Ganga Energy",
    "Ishaan Auto", "Kavach Security", "KiranaKart", "Kosh Capital", "Lakshya Learning",
    "Lotus Logistics", "Meghdoot Telecom", "Mitra Mobility", "Navrang Fashion", "Nexora Labs",
    "Nilgiri Brands", "Oakleaf Analytics", "Orbit Edu", "Pehel Finserv", "Pixelwala",
    "Prism Payments", "Quanta Weave", "Rangoli Studios", "Ritu Retail", "Sahaj Pay",
    "Saral HR", "Setu Banking", "Shikhar Realty", "Sutra Design Co", "Taarak Travel",
    "Tarang Digital", "Trinetra AI", "Vayu Cloud", "Veda Pharma", "Zenvia Systems",
)
CITIES = (
    "Ahmedabad", "Bengaluru", "Chandigarh", "Chennai", "Delhi", "Gurugram", "Hyderabad",
    "Indore", "Jaipur", "Kochi", "Kolkata", "Mumbai", "Noida", "Pune", "Vadodara",
)
ROLES = {
    "software_engineering": (
        ("Backend Engineer", "Frontend Engineer", "DevOps Engineer", "Java Developer"),
        "build and maintain production services, review changes, and debug failures with the engineering team",
    ),
    "data_ai": (
        ("Data Analyst", "Data Engineer", "Data Scientist", "ML Engineer", "NLP Engineer"),
        "turn raw data into reliable datasets or models, validate the results, and share findings with business partners",
    ),
    "product": (
        ("Product Manager", "Product Analyst", "Associate Product Manager"),
        "prioritise the roadmap, talk to users, and define the success metrics for upcoming launches",
    ),
    "design": (
        ("Graphic Designer", "UI/UX Designer", "Product Designer", "Visual Designer"),
        "translate user needs into visual concepts, iterate on feedback, and prepare design assets for handoff",
    ),
    "sales": (
        ("Sales Executive", "Inside Sales Associate", "Account Executive", "Business Development Manager"),
        "qualify leads, maintain the CRM pipeline, and build customer relationships from first meeting to contract",
    ),
    "marketing": (
        ("Content Marketer", "SEO Specialist", "Digital Marketing Manager", "Performance Marketing Lead"),
        "plan campaigns, review channel performance, and work with the creative team to improve messaging",
    ),
    "operations": (
        ("Operations Manager", "Logistics Coordinator", "Customer Support Lead", "Supply Chain Analyst"),
        "coordinate daily operations, resolve escalations, and document processes so the team can improve turnaround times",
    ),
    "finance_hr": (
        ("Accountant", "Financial Analyst", "HR Executive", "Payroll Specialist"),
        "maintain accurate records, prepare recurring reports, and check that the team follows internal policy and deadlines",
    ),
}
WORK_MODES = {
    "onsite": ("This is a work-from-office role.", "Yeh role pura work from office hai."),
    "hybrid": ("Hybrid setup, three days in office.", "Hybrid model hai, hafte mein do din office aana hoga."),
    "remote": ("Fully remote, work from anywhere in India.", "Yeh fully remote job hai, ghar se kaam karo."),
}
SPLIT_SIZES = {"train": 1600, "val": 200, "test": 200}


def make_post(rng):
    category = rng.choice(tuple(ROLES))
    titles, duties = ROLES[category]
    title = rng.choice(titles)
    hinglish = rng.random() < 0.40
    company = None if rng.random() < 0.15 else rng.choice(COMPANIES)
    work_mode = None if rng.random() < 0.14 else rng.choice(tuple(WORK_MODES))
    omitted_city = 0.45 if work_mode == "remote" else 0.19
    city = None if rng.random() < omitted_city else rng.choice(CITIES)
    experience = None if rng.random() < 0.11 else rng.choice([0, 1, 1, 2, 2, 3, 4, 5, 6, 8, 10])
    salary = None if rng.random() < 0.20 else rng.randint(8, 120) / 2

    if hinglish:
        opening = f"{company} mein ek {title} ki zaroorat hai." if company else f"Hamein ek {title} chahiye."
    else:
        opening = f"Exciting opening at {company}: {title}." if company else f"Open role: {title}."

    details = []
    if work_mode:
        details.append(WORK_MODES[work_mode][hinglish])
    if city:
        if work_mode == "remote":
            details.append(f"The core team for this remote role is based in {city}.")
        else:
            details.append(f"Job location {city} hai." if hinglish else f"Location: {city}.")
    if experience is not None:
        if experience == 0:
            details.append("Freshers bhi apply kar sakte hain." if hinglish else "Freshers are welcome.")
        elif hinglish:
            details.append(f"Kam se kam {experience} saal ka experience chahiye.")
        else:
            upper = experience + rng.choice((2, 3, 4))
            details.append(f"Relevant experience: {experience} to {upper} years.")
    if salary is not None:
        lower = max(1, salary - rng.choice((2, 3, 4, 6)))
        variants = (f"Package {salary:g} LPA tak, interview ke basis par.",
                    f"Salary {lower:g} se {salary:g} LPA tak milegi.") if hinglish else (
                        f"CTC up to {salary:g} LPA.", f"Compensation: {lower:g} to {salary:g} LPA plus bonus."
                    )
        details.append(rng.choice(variants))
    rng.shuffle(details)

    context = [
        f"Key responsibilities: you will {duties}.",
        f"Our team has over {rng.choice((20, 50, 120, 300))} people and works across several functions.",
        f"A notice period of up to {rng.choice((15, 30, 60))} days is fine. The selection process has three rounds.",
        "You will get a learning budget and regular feedback from your manager during onboarding.",
        "Share an updated CV and a short note on a recent project when you apply.",
    ]
    if hinglish:
        context.append("Team ke saath milkar kaam karna hoga aur deadlines meet karni hongi.")
    post = " ".join([opening, *details, *context])
    assert 80 <= len(post.split()) <= 200
    return post, {
        "role_category": category,
        "work_mode": work_mode,
        "company": company,
        "location": city,
        "min_experience_years": experience,
        "salary_lpa_max": salary,
    }


def main():
    parser = argparse.ArgumentParser(description="Create a fresh synthetic job-post dataset.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    rng = random.Random(args.seed)
    seen = set()
    for split, count in SPLIT_SIZES.items():
        with (args.output_dir / f"{split}.jsonl").open("w", encoding="utf-8") as output:
            for index in range(count):
                post, label = make_post(rng)
                while post in seen:
                    post, label = make_post(rng)
                seen.add(post)
                row = {"id": f"jp_new_{split}_{index:05}", "input": post, "output": label}
                output.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
