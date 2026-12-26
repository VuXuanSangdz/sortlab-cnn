"use strict";
const fs = require("node:fs");
const { pipeline } = require("node:stream/promises");

async function main() {
  const [, , keyFile, output] = process.argv;
  if (!keyFile || !output) throw Error("node scripts/backup.cjs <admin key file> <output.zip>");
  const key = fs.readFileSync(keyFile, "utf8").trim();
  const response = await fetch("https://sortlab-training-9rbo.onrender.com/v1/backup", {
    headers: {Authorization: "Bearer " + key}, redirect: "error"
  });
  if (!response.ok || response.headers.get("content-type") !== "application/zip") throw Error("Backup failed: "+response.status);
  await pipeline(response.body,fs.createWriteStream(output,{flags:"wx",mode:0o600}));
  console.log("Saved",output);
}
main().catch(error => {console.error(error.message);process.exitCode=1;});
