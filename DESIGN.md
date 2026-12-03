## User story

The target users for NYC Rental Agents are all New Yorkers who are looking for their next apartment. New Yorkers need to move apartments quite frequently and it is a painful process. An agent to identify high quality apartments that match the users search criteria is a great tool.

## Design

The agent has seen over 1000 Manhattan rental apartments in the $3k-$12k price range. The apartment listings are stored in a Google Cloud database. The images provided in the apartment listing are independently evaluated by the Gemini API to get quantifiable metrics. Regression models are ran on the listing population to evaluate apartment deal scores. The agent has read access to the full database and uses this information to answer user questions. 

Additionally, the agent has the below features:
- Using the Google Places API, the agent gets additional information about NYC, including neighborhood attractions and expected commute times. It can also display listings on an interactive map
- The agent can build charts and perform data analysis on dataset of lists to get insight into NYC rental market
- User profiles allows the agent to retain cross-session memory about a user such as their price range and favorite amenities

## Evaluations

Langfuse is used for evaluations on Text2SQL query generations and tool calls. When the agent calls run_sql, that retriever span gets five scores: the statement was read-only, it executed, it kept the active-listing filter, the neighborhood and amenity values exist in the catalog, and how many rows came back.



## Token cost



## Metrics

Text2SQL queries required to answer a question

## Risks

Determining better locations within neighborhoods without telling the agents specific streets to prioritize
