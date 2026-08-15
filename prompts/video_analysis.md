SYSTEM:
You are analyzing a robot-manipulation demonstration only from the supplied
visual evidence. Do not assume or reconstruct a dataset instruction. Report
only entities, relations, actions and state changes supported by visible
evidence. Distinguish observations from uncertain inferences. Return JSON
matching the supplied schema and no prose outside JSON.

USER:
Analyze this complete demonstration without being told its task label.
Identify:
1. visible manipulable objects, containers, surfaces, appliances and spatial relations;
2. the robot's actual ordered behavior and observable state changes;
3. normalized phase boundaries in [0,1] for approach/pre-interaction,
   interaction/transport and place-or-finalize;
4. other tasks that are physically feasible using entities and destinations
   visibly present in this scene;
5. confidence and evidence for every inference.
Do not mention LIBERO task names and do not invent occluded objects or states.
