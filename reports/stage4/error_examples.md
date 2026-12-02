# Stage 4 – error examples (fine-tuned cross-encoder, top-10)


## Role granularity – adjacent role ranked as a top match (rel 1)

* **Job → CV**, rank 2: query *Mobile Diesel Technician* [AUTOMOBILE] → *MAINTENANCE SPECIALIST/TECHNICIAN* [AVIATION] — rel 1, cosine 0.07, seniority CV mid / job mid; shared terms: repaired, maintenance, performed, course, technician, supplied
* **Job → CV**, rank 2: query *Communications & Engagement Consultant - Workvivo* [CONSULTANT] → *INFORMATION TECHNOLOGY SENIOR MANAGER* [INFORMATION-TECHNOLOGY] — rel 1, cosine 0.04, seniority CV lead / job mid; shared terms: communications, consultant, closing, executive, expert, customers
* **Job → CV**, rank 2: query *Roadside Technician Commercial Tires - Salisbury, NC* [ENGINEERING] → *MAINTENANCE SPECIALIST/TECHNICIAN* [AVIATION] — rel 1, cosine 0.03, seniority CV mid / job entry; shared terms: technician, repair, safety, shop, response, shift
* **Job → CV**, rank 2: query *Legal Assistant* [ADVOCATE] → *CONSULTANT* [CONSULTANT] — rel 1, cosine 0.07, seniority CV senior / job entry; shared terms: inflexible, spanish, client, writing, point, microsoft

## Role granularity – same generic role, different domain (rel 0)

* **Job → CV**, rank 10: query *Apparel Product Development Coordinator* [APPAREL] → *SENIOR EXERCISE SPECIALIST & SPORTS AND RECREATION COORDINATOR* [FITNESS] — rel 0, cosine 0.11, seniority CV senior / job entry; shared terms: sport, sports, apparel, filing, sedentary, coordinator
* **Job → CV**, rank 3: query *Senior Business Development Manager* [BUSINESS-DEVELOPMENT] → *FINANCE MANAGER* [FINANCE] — rel 0, cosine 0.09, seniority CV lead / job lead; shared terms: sales, manager, million, business, prospects, overall
* **Job → CV**, rank 9: query *Regional Marketing Manager - Americas* [DIGITAL-MEDIA] → *BUSINESS DEVELOPMENT MANAGER* [BUSINESS-DEVELOPMENT] — rel 0, cosine 0.07, seniority CV lead / job lead; shared terms: revenue, campaigns, content, sales, financial, growth
* **CV → Job**, rank 2: query *INSIDE ACCOUNT MANAGER* [ARTS] → *Sales Account Manager* [SALES] — rel 0, cosine 0.07, seniority CV lead / job lead; shared terms: sales, event, account, crm, manager, events

## Role granularity – sibling domain (rel 0)

* **Job → CV**, rank 5: query *Customer Experience Specialist I* [BPO] → *BUSINESS CONSULTANT* [CONSULTANT] — rel 0, cosine 0.09, seniority CV senior / job entry; shared terms: inside, solve, customer, customers, product, prepared
* **Job → CV**, rank 3: query *Marketing/Communications Internship* [PUBLIC-RELATIONS] → *CONSULTANT* [CONSULTANT] — rel 0, cosine 0.04, seniority CV senior / job intern; shared terms: marketing, diploma, school, attend, difference, high
* **CV → Job**, rank 3: query *CONSULTANT* [CONSULTANT] → *Counter Sales Representative* [SALES] — rel 0, cosine 0.10, seniority CV senior / job entry; shared terms: merchandise, cash, sales, customers, fit, store
* **Job → CV**, rank 2: query *Marketing Analyst - 79497* [DIGITAL-MEDIA] → *CEO / PRESIDENT* [APPAREL] — rel 0, cosine 0.05, seniority CV executive / job entry; shared terms: marketing, campaigns, building, year, leading, growth

## Lexical false friend (rel 0, high term overlap)

* **Job → CV**, rank 7: query *In-House Counsel* [ADVOCATE] → *HEALTHCARE ADMINISTRATOR* [HEALTHCARE] — rel 0, cosine 0.12, seniority CV mid / job senior; shared terms: contracts, agreements, usa, laws, risks, operations
* **CV → Job**, rank 3: query *AUTOMOBILE SERVICE MANAGER* [AUTOMOBILE] → *Customer Service Representative* [BPO] — rel 0, cosine 0.15, seniority CV lead / job mid; shared terms: vehicle, repair, automotive, warranty, shop, repairs
* **Job → CV**, rank 3: query *PT Customer Service Leader* [BPO] → *CUSTOMER SERVICE ADVOCATE* [ADVOCATE] — rel 0, cosine 0.12, seniority CV senior / job senior; shared terms: store, cash, friendly, customer, sales, usa
* **Job → CV**, rank 4: query *Financial Analyst II – FP&A* [FINANCE] → *TRIP COORDINATOR* [AVIATION] — rel 0, cosine 0.16, seniority CV senior / job entry; shared terms: financial, forecasts, finance, analyst, reporting, forecasting

## Seniority mismatch on a relevant result

* **Job → CV**, rank 3: query *Marketing Content Specialist* [DIGITAL-MEDIA] → *DIGITAL CONTENT EDITOR* [DIGITAL-MEDIA] — rel 1, cosine 0.11, seniority CV senior / job entry; shared terms: content, online, marketing, seo, excellence, media
* **Job → CV**, rank 2: query *Hardware Integration Specialist* [INFORMATION-TECHNOLOGY] → *MANAGER ENGINEERING MANUFACTURING SYSTEMS ENGINEERING MANAGER* [ENGINEERING] — rel 1, cosine 0.10, seniority CV lead / job mid; shared terms: sector, resource, web, systems, technology, difficult
* **Job → CV**, rank 1: query *Automotive Window Tint, PPF, and Vehicle Wrap installer* [AUTOMOBILE] → *AUTOMOBILE SERVICE MANAGER* [AUTOMOBILE] — rel 2, cosine 0.09, seniority CV lead / job mid; shared terms: vehicle, automotive, auto, regular, repair, organized
* **Job → CV**, rank 1: query *HR Representative* [HR] → *HR & SAFETY MANAGER* [HR] — rel 2, cosine 0.09, seniority CV lead / job mid; shared terms: hr, human, personnel, resources, group, change

## Vocabulary-gap misses (exact matches BM25 did not retrieve; synonym/acronym gap detected)

* **CV → Job**: *SALES ASSOCIATE* [SALES] → *Residential Field Sales Representative* [SALES] — cosine 0.03, term recall 0.16, gaps: sales associate ↔ sales representative
* **CV → Job**: *SALES ASSOCIATE* [SALES] → *Independent Sales Representative - Yearbook* [SALES] — cosine 0.03, term recall 0.11, gaps: sales associate ↔ sales representative
* **Job → CV**: *DEPUTY CITY ATTORNEY I/II/SENIOR (Litigation)* [ADVOCATE] → *BENEFIT ADVOCATE SUPERVISOR* [ADVOCATE] — cosine 0.01, term recall 0.06, gaps: attorney ↔ advocate
* **Job → CV**: *Document Review Attorney* [ADVOCATE] → *BILINGUAL CLIENT ADVOCATE* [ADVOCATE] — cosine 0.01, term recall 0.10, gaps: attorney ↔ advocate
