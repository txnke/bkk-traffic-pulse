# Video script: BKK Traffic Pulse (target 14:00, limit 15:00)

T = Tom (about 7:25 incl. the demo), P = Jacopo (about 6:25). Times are rough speaking times. The slides carry little text on purpose,
so the explanation is spoken. Read each part once or twice before recording; don't read it word for word.

| Slide | Who | Time |
|---|---|---|
| Title | P | 0:20 |
| Four questions | P | 0:30 |
| The raw data | P | 0:45 |
| Five scraped datasets | P | 0:40 |
| Architecture | T | 0:40 |
| Component 1 (diagram) + files to camera-slots | T | 0:50 |
| Four cleaning rules | T | 0:45 |
| Detector misses motorbikes | T | 0:45 |
| Component 2 (diagram) + no lunch dip | P | 0:45 |
| Two kinds of roads | P | 0:50 |
| Weekends | P | 0:35 |
| Heavy rain | P | 0:50 |
| Predicting congestion | T | 0:55 |
| Component 3 (diagram) + dashboard | T | 0:30 |
| Live demo | T | 3:00 |
| Component 4 (diagram) + five findings | P | 0:50 |
| Gen AI usage | P | 0:20 |

**Title (P).** Hi, we are Tom and Jacopo. Our project is BKK Traffic Pulse: what one week of photos from 100 Bangkok traffic cameras tells us about the city's traffic. The map shows the cameras over 6,100 places from OpenStreetMap.

**Four questions (P).** We ask four questions. When is traffic busy? Where: do all roads behave the same way? Why: what do rain or markets change? And next: can we predict congestion? These are two of our raw images, by day and at night, with the boxes our detector found.

**The raw data (P).** The data is 61,319 photos from 100 cameras, one about every ten minutes from 6 am to 10 pm, for one week in August. There are no labels and no counts, just pixels and a file name with the camera, a Thai location name and the time. Before any analysis we had to solve five problems: duplicates and gaps, broken or turned cameras, only pixels, blur and darkness, and Thai-only names.

**Five scraped datasets (P).** To explain traffic we scraped five datasets from three providers: hourly weather and air quality from Open-Meteo; points of interest from OpenStreetMap's Overpass API and an English address and district from Nominatim; and district population from Wikipedia with BeautifulSoup, cross-checked with read_html. Every camera was matched to its district. Downloading OSM roads failed because the servers were overloaded.

**Architecture (T).** This is the whole project on one diagram. The inputs on the left; component 1, data engineering, on Colab with a GPU; it writes clean tables. Component 2 does the data science and machine learning with MLflow; component 3 is the Streamlit dashboard plus an API and an MCP server; component 4 is our insights. The orange box will show where we are.

**Component 1 / files to camera-slots (T).** From 61,319 files we drop 458 duplicate slots and 497 blank frames, leaving 60,364 valid frames. YOLO11s finds 405,507 vehicles. The result is 63,700 camera-slots, 94.8 percent observed; short gaps are interpolated, longer ones get the camera's median. Two lessons: a simple brightness-by-hour plot showed our time-zone shift was wrong, and 15-minute slots silently lost a third of the images.

**Four cleaning rules (T).** Raw detections aren't traffic. Parked cars are removed, about 3,900 boxes. YOLO often sees the rider but not the motorbike, so a person on the road counts as a motorbike. A road mask per camera removes sidewalks. And passenger car units give one load number. Because every camera sees a different piece of road, congestion is a percentile within each camera, and nothing about the test day leaks into training.

**Detector misses motorbikes (T).** We counted vehicles by hand in 69 images. The detector finds about two thirds of the cars, but only 30 percent of motorbikes by day and 13 percent at night. Corrected, motorbikes are about a third of traffic, not a sixth. That's why we always compare a camera with itself.

**Component 2 / no lunch dip (P).** Each camera is divided by its own weekly mean, so big and small roads count equally. On weekdays traffic jumps at 7 and stays 11 to 42 percent above average until 6 pm, with peaks around 7:30 and 5:20. There is no lunch dip. The drop after dark is partly the detector.

**Two kinds of roads (P).** We clustered the daily shapes of all cameras with KMeans. The silhouette score clearly picks two clusters: 93 cameras with this all-day plateau, and seven corridors with a sharp evening rush at 2.6 times their mean. On the right, two cameras at the same junction: the direction towards Ratchayothin carries the morning commute, the other one doesn't.

**Weekends (P).** 94 of 100 cameras are quieter on weekends, on average 20 percent. The exceptions are Chatuchak Park, next to the weekend market, at plus 25, and Sao Chingcha in the Old Town. Cameras with more malls and markets nearby lose less traffic.

**Heavy rain (P).** We compare each rainy slot with dry slots at the same camera, hour and day type, with bootstrap confidence intervals. Light rain changes nothing. From 2 millimetres per hour, occupancy rises about 3 percent while the number of vehicles doesn't: the same cars, closer together. The rainiest day also had the most jams; with seven days that's a hint, not a proof.

**Predicting congestion (T).** We predict Low, Medium or High per camera and slot. The last day is the test set, used once; on the other days we tune with GridSearchCV and leave-one-day-out cross-validation, optimising macro F1, and log everything in MLflow. Random Forest reaches 0.47 when planning ahead and 0.50 with the last hour; for unseen cameras a decision tree gets 0.43. The baseline is 0.20. The ceiling is the data: a snapshot catches the traffic light at a random moment.

**Component 3 / dashboard (T).** The dashboard uses exactly the same chart code as these slides. It follows the design rules from class: the key number with context at the top left, the chart type chosen by the question, and orange only for what matters. The same functions are also available as a FastAPI service and as an MCP server for AI assistants. Let me show it.

**Live demo (T, about 3 minutes).** Home: move the hour slider from 8 to 17 and watch the map. Camera Explorer: camera 176 Chatuchak, the week and the heat map. Patterns: switch weekday or weekend. Weather and Air. Predictor: same camera at 18:00, rain off and on. Data Quality: the funnel and the detector check.

**Component 4 / five findings (P).** Five findings. Rush hour lasts all day, so the route matters more than the time you leave. Seven corridors need attention between 4 and 6 pm. Opposite directions behave differently, so plan per approach. Weekends are quieter except near markets. And only heavy rain matters. The limits: one week, daytime only, coarse weather, and a detector that misses motorbikes at night.

**Gen AI usage (P).** We used Claude to plan and draft code and slides; we ran everything on the real data, labelled the validation images, fixed the problems and checked every number. Code, data and slides are in the Drive folder. Thank you!
