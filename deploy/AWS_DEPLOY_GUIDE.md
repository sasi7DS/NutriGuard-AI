# Deploy NutriGuard AI on AWS EC2 (Step 14b)

**Result:** the full API (photo → report, review queue, similar products) runs online at `http://<your Elastic IP>/demo`. It uses the same Neon database as your laptop.

**What runs where:**
```
Browser ──HTTP──► AWS EC2 m7i-flex.large (Singapore) ── Docker container: FastAPI + all models
                                                  └──► Neon PostgreSQL (Singapore)
```

**Cost:** paid from your AWS free-plan credits.
- `m7i-flex.large` is free-plan eligible. It costs about $0.12 per hour while **running**, so about $3 per day if left on.
- A **stopped** instance only pays for its disk (about $2–3 a month) and the Elastic IP (about $3.60 a month).
- Plan: test it, stop it, then start it again the day before the evaluation.

**Time:** about 45–60 minutes the first time, most of it waiting for the Docker build.

---

## A. Account safety (5 minutes)
1. Sign in to the AWS console. Top right, choose the region **Asia Pacific (Singapore) ap-southeast-1**, the same region as Neon. Use this region for **everything** below.
2. **Budget alert:**
   - Search **Budgets** → **Create budget** → **Use a template** → **Monthly cost budget**.
   - Amount: **10 USD**, with your email → **Create**.
   - You get an email if spending heads past $10. (Creating a budget is also one of the free-plan activities that earns extra credits.)

## B. Launch the server (10 minutes)
**EC2** → **Instances** → **Launch instances**, then fill in:

| Setting | Value |
|---|---|
| Name | `nutriguard-api` |
| Application and OS image | **Ubuntu Server 24.04 LTS** (64-bit x86) |
| Instance type | **m7i-flex.large** (2 vCPU, 8 GB RAM; marked *Free tier eligible*). If it is not offered, use **c7i-flex.large** (4 GB). |
| Key pair | **Create new key pair** → name `nutriguard-key`, type RSA, format **.pem** → it downloads. Move it to `C:\Users\Admin\.ssh\nutriguard-key.pem`. **Keep it private, and never put it in the project folder.** |
| Network settings → Firewall | **Create security group**: ✅ Allow SSH traffic from **My IP**. ✅ Allow HTTP traffic from the internet. |
| Configure storage | **30 GiB**, gp3 |

Click **Launch instance**, then wait until **Instance state = Running** and **Status checks = 2/2 passed** (about 2 minutes).

## C. Give it a fixed address (Elastic IP, 2 minutes)
1. **EC2** → **Elastic IPs** → **Allocate Elastic IP address** → **Allocate**.
2. Select it → **Actions** → **Associate Elastic IP address** → Instance: `nutriguard-api` → **Associate**.
3. Write down the address (for example `13.229.x.x`). It is your permanent link, so it stays the same after a stop and start.

## D. On your laptop: make the bundle, upload it, connect (10 minutes)
Use PowerShell in the project folder, with `.venv` active:
```powershell
python deploy/make_bundle.py                 # makes nutriguard_deploy.zip (about 41 MB, no .env inside)

# SSH refuses a key file that other Windows users could read. Fix the permissions once:
icacls "$HOME\.ssh\nutriguard-key.pem" /reset
icacls "$HOME\.ssh\nutriguard-key.pem" /grant:r "$($env:USERNAME):(R)"
icacls "$HOME\.ssh\nutriguard-key.pem" /inheritance:r

# Upload the bundle and your .env (replace 13.229.x.x with YOUR Elastic IP)
scp -i "$HOME\.ssh\nutriguard-key.pem" nutriguard_deploy.zip .env ubuntu@13.229.x.x:~

# Connect (type 'yes' the first time)
ssh -i "$HOME\.ssh\nutriguard-key.pem" ubuntu@13.229.x.x
```

## E. On the server: build and start (about 15 minutes, mostly waiting)
You are now inside the server (the prompt looks like `ubuntu@ip-...:~$`):
```bash
sudo apt-get update -y && sudo apt-get install -y unzip
mkdir -p nutriguard && unzip -o nutriguard_deploy.zip -d nutriguard && mv -f .env nutriguard/
cd nutriguard
bash deploy/setup_ec2.sh
```
The script installs Docker, builds the image (10–15 minutes the first time), starts the container with `--restart unless-stopped`, and waits until `/health` answers. At the end it prints:
```
>> Ready. Open http://13.229.x.x/demo  and  http://13.229.x.x/docs
```
Type `exit` to leave the server. **The app keeps running.**

## F. Test from your browser
- `http://<Elastic IP>/health`: `database_ok: true` and `models_loaded` should list 7 models.
- `http://<Elastic IP>/demo`: upload a label photo. The **Review queue** tab also shows the reports you made on your laptop, because both use the same Neon database.
- `http://<Elastic IP>/docs`: every endpoint, with "Try it out".
- The summary is the **template** online (Ollama is not installed on the server). This is expected and planned.

## G. Stop / start: save credits (do the rehearsal once!)
- **Stop:** EC2 → Instances → select → **Instance state → Stop instance**. No compute charges while stopped.
- **Start:** **Instance state → Start instance**. Wait about 3 minutes (boot + model loading), then open `/health`. Docker starts the app by itself, so there is nothing to type.
- **Rehearsal now:** stop → start → open `/demo`. If that works, the day-before start will work too.
- **Plan:** stopped after testing; start on 28 Nov (mock interview) and keep it running until the evaluation on 29 Nov is done.

## H. After the evaluation (after 29 Nov)
1. **Terminate** the instance (Instance state → Terminate). This deletes the server and its disk.
2. **Release** the Elastic IP (Elastic IPs → Actions → Release). An unattached Elastic IP still costs money.
3. Optional: delete the key pair and the security group.

---

## Useful commands on the server
```bash
sudo docker ps                              # is the container running? (STATUS shows healthy after about 2 minutes)
sudo docker logs --tail 50 nutriguard       # the last 50 log lines
sudo docker restart nutriguard              # restart the app
free -h                                     # memory in use
```
**Update after a code change:** on the laptop run `python deploy/make_bundle.py` and `scp` the zip again. On the server run:
```bash
unzip -o ~/nutriguard_deploy.zip -d ~/nutriguard && cd ~/nutriguard && bash deploy/setup_ec2.sh
```

## Troubleshooting
| Problem | Fix |
|---|---|
| `UNPROTECTED PRIVATE KEY FILE` | Run the three `icacls` lines in D. |
| `ssh` / `scp` hangs or times out | Your home IP changed. EC2 → Security groups → your group → Edit inbound rules → SSH → Source **My IP** → Save. |
| `/health` shows `database_ok` with an error | Check `.env` on the server: `cat ~/nutriguard/.env \| cut -c1-40` (shows only the start). Then run `bash deploy/setup_ec2.sh` again. |
| The page does not open at all | Was HTTP allowed in the security group (B)? Is the container up (`sudo docker ps`)? |
| The build stops with a pip error | Copy the last 20 lines of the error and ask. |
| The first request after a start is slow | Normal: the models are loading and Neon is waking from its pause. |

**Security note:** this is a demo, served over plain HTTP with no login. Share the link only with examiners and interviewers. The Neon password lives only in `.env` on the server, never inside the Docker image.
