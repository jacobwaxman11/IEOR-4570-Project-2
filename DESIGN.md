## User story

The target users for NYC Rental Agents are all New Yorkers who are looking for their next apartment. New Yorkers need to move apartments quite frequently and it is a painful process. An agent to identify high quality apartments that match the users search criteria is a helpful tool.

## Design

The agent has seen over 1000 Manhattan rental apartments in the $3k-$12k price range. The apartment listings are stored in a Google Cloud database. The images provided in the apartment listing are independently evaluated by the Gemini API to get quantifiable metrics. A regression model is ran on the listing population to predict rent price and evaluate apartment deal scores. The agent has read access to the full database and uses this information to answer user questions. 

Additionally, the agent has the below features:

- Using the Google Places API, the agent gets additional information about NYC, including neighborhood attractions and expected commute times. It can also display listings on an interactive map.
- The agent can build charts and perform data analysis on the listings database to present insights into NYC rental market.
- User profiles allows the agent to retain cross-session memory. Saved listings are provided to the agent across sessions to provide valuable information, such as a user's price range and preferred amenities, and neighborhood. 



## Evaluations

Langfuse is used for evaluations on tool calls and Text2SQL query generations. A gold dataset used for offline evaluations helped improve SQL generation. When the agent calls run_sql, that retriever span gets five scores: the statement was read-only, it executed, it kept the active-listing filter, the neighborhood and amenity values exist in the catalog, and how many rows came back.

## Token cost

Using Langfuse and Google Cloud Consolue, I have estimated the average cost drivers for my agent:
- Chat: ~$0.035 per user question & agent response
    - The main driver is scheme training and Text2SQL generation. Reusing sessions leads to cheaper price-per questions as the agent retains the database scheme in its context window instead of needing to start from fresh.
- Apartment listing image scoring: ~$0.018 per listing
    - Over time, I have been refining this approach. I score at most 15 images per apartment, since for most listings, any image after is typically junk (such as pictures of the neighborhood or Central Park).


## Metrics

- Average time per response:
    - To keep users engaged, I need my agent to have a relatively fast response time.
    - My agent currently takes ~30-40 seconds to learn the database scheme (read_mappings task) after the first chat in a new session
    - After it has learned the scheme, there is more variabilitiy in how long it takes to run the first task using it. A standard search_listings tool call (requiring a Text2SQL generation) takes ~45-90 seconds. This considers a search including price, neighborhood, amenities, etc. Reasons that can increase response time is using terms that the agent is familiar with, but not encoded in the Database. For example, listings are provided with strict neighborhood codes, like Lenox Hill as opposed to the more generalized "Upper East Side" code. The agent processes this term as an alias before querying the database. Other variability I noticed came from unusual requests, such as "rent controlled" or some differences in amenity terminology (terrace vs balcony)
    - Follow up questions were generally quicker since the agent already learned the database mappings, averaging between ~30-60 seconds.
- Clicks on listing links:
    - The best way to know if a user found what they were looking for is if the user clicked the listing link the agent provided. Tracking a "conversion" proportion would let me know if the agent provides wortwhile results.
    - Follow up questions are difficult to measure - are users responding because they didn't like the results, because they want to expand (or refine) their results. I would explore additional ways to measure user conversion / approval based on how they create new sessions vs follow up in existing thread (and how).
- Listing database:
    - The more listings my agent knows, the better. Adding more listings to my database will improve regression results (more training data), which will increase user satisfaction. A few categories should be considered: Total listings, Listing per neighborhood Listings per bedroom count.

## Risks
- Regression output:
    - My current out-of-fold ridge regression model is based on 53 different features (largely one-hot-encoded neighborhood features).
    - R^2 on log rent price is .77 and Adj R^2 is .76, so encouraging results showing that explanatory power is not just the result of lots of features.
    - Features with largest coefficients are sqft, bedrooms, bathrooms, apt_quality (metric generative by AI image review), and neighborhood categories.
    - Median error in rent price is $462 (ideally this would decrease as the model sees more listings) 
    - One possible way to improve regression output is to generate regressions targeted to specific user queries. Instead of having all apartments considered, filtering the database on only apartments in the user's valid considerations should limit some of the noise.
- Neighborhood training:
    - Determining better preferred NYC neighborhoods is challenging. I do not want to introduce bias into the model by saying which neighborhoods are better than others. This would ideally be done just by pure analysis of regression results and average price per neighborhood.
    - Another challenge is evaluating locations within neighborhoods without telling the agents specific streets to prioritize. For example: York Ave and 63rd st && 73rd st and Park ave are both on the Upper East Side. Most people would agree that 73rd & Park is a better location; however, similar to the above, I would like to avoid hard-coding any bias into the model.