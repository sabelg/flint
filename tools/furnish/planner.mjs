import {readFileSync} from "node:fs";
import {placementRules} from "../../examples/art_gallery/fern-stall/placements.js";
import {furnish,validateAisle} from "../../examples/art_gallery/fern-stall/furnish.js";

try {
  const {project,layout,brief,selected,validate,keepAisle}=JSON.parse(readFileSync(0,"utf8"));
  const rules=placementRules(project);
  const current=rules.read(layout??{version:1,project:project.id,placements:project.placements});
  if(validate && keepAisle)validateAisle(project,current,rules);
  console.log(JSON.stringify(validate?rules.file(current):furnish(brief,current,rules,selected)));
} catch(error) {
  console.error(error.message);
  process.exitCode=1;
}
