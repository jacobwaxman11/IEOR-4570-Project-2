## User story

The target users for NYC Rental Agents are all New Yorkers who are looking for their next apartment. New Yorkers need to move apartments quite frequently and it is a painful process. An agent to identify high quality apartments that match the users search criteria is a helpful tool.

## Design

The agent has seen over 1000 Manhattan rental apartments in the $3k-$12k price range. The apartment listings are stored in a Google Cloud database. The images provided in the apartment listing are independently evaluated by the Gemini API to get quantifiable metrics. A regression model is ran on the listing population to predict rent price and evaluate apartment deal scores. The agent has read access to the full database and uses this information to answer user questions. 

Additionally, the agent has the below features:

- Using the Google Places API, the agent gets additional information about NYC, including neighborhood attractions and expected commute times. It can also display listings on an interactive map.
- The agent can build charts and perform data analysis on the listings database to present insights into NYC rental market.
- User profiles allows the agent to retain cross-session memory, such as a user's price range and preferred amenities.



## Evaluations

Langfuse is used for evaluations on tool calls and Text2SQL query generations. A gold dataset used for offline evaluations helped improve SQL generation. When the agent calls run_sql, that retriever span gets five scores: the statement was read-only, it executed, it kept the active-listing filter, the neighborhood and amenity values exist in the catalog, and how many rows came back.

## Token cost



## Metrics

Text2SQL queries required to answer a question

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