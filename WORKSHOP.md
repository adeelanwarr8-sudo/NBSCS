# Planner workshops (plan step 16)

Two half-day workshops, one with Stockholm planners and one with Kristianstad planners. Goal: planners use
the tool on their own questions, and we learn what to fix before version 1.0.

## Before the workshop
- Deploy the current version (Streamlit Cloud link, or the Docker image on the project server).
- Check the full-engine button works (GitHub token in the app's secrets).
- Print the two-page PDF of the default scenario as a hand-out.

## Tasks (about 20 minutes each, in pairs)
1. **Read the baseline.** Open your municipality. Switch the map layers. Which areas are hottest? Where does
   most nitrogen come from?
2. **House 6,000 new residents.** Compare 80% infill with 20% infill. What happens to carbon, car emissions,
   farmland and heat? Save both scenarios.
3. **Add nature-based solutions.** Add trees, green roofs and wetlands, and draw a green corridor on the map.
   Which measure does most for heat? For nitrogen?
4. **Compare.** On the Compare tab, put your scenarios side by side. Which would you take to a political
   committee, and why?
5. **Optimise.** Set a land budget and a cost ceiling. Load one Pareto-optimal placement as a scenario. Does
   it make sense on the ground?
6. **Check a result.** Run the full engine on one scenario and compare with the surrogate.

## Feedback (log in feedback_log.csv: date, municipality, participant role, task, issue, severity 1-3, suggestion)
- Was anything unclear or misleading on the cards or the map?
- Which result did you trust least, and why?
- What would you need before using this in a real planning case?
- Which missing lever or result matters most?

## After the workshops
Fix the severity-1 issues, rerun the tests (`python -m pytest`), update the Method tab, and tag version 1.0.
