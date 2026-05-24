# Deployment

This walks through deploying the MLB score predictor from your desktop using
the AWS SAM CLI.

## 1. Install prerequisites

```bash
# AWS CLI v2
brew install awscli            # or download from aws.amazon.com/cli
aws --version

# AWS SAM CLI
brew install aws-sam-cli
sam --version

# Docker (only needed for `sam build --use-container`)
docker --version
```

## 2. Configure AWS credentials

```bash
aws configure
# AWS Access Key ID:     <your key>
# AWS Secret Access Key: <your secret>
# Default region:        us-east-1   (or wherever you want the stack)
# Default output format: json
```

The deploying IAM principal needs permission to create:
- Lambda functions
- API Gateway HTTP APIs
- S3 buckets
- IAM roles (for the Lambda execution roles)
- EventBridge rules

The `AdministratorAccess`-equivalent will work; for least-privilege use the
[SAM permissions reference](https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/sam-permissions.html).

## 3. Build and deploy

```bash
cd infrastructure
sam build --use-container
sam deploy --guided
```

`--guided` walks you through:
- Stack name (default: `mlb-predictions`)
- Region
- Whether to confirm changes (recommended: yes)
- Whether to allow IAM role creation (yes)
- Save these answers to `samconfig.toml`? (yes)

## 4. Get the API endpoint

After `sam deploy` finishes, the outputs section will look like:

```
Key                 PredictionsUrl
Description         Full URL that returns today's predictions as JSON.
Value               https://abcd1234.execute-api.us-east-1.amazonaws.com/prod/predictions
```

Copy the `PredictionsUrl` value into the Discord bot configuration. That's it.

You can also retrieve the URL later via:

```bash
aws cloudformation describe-stacks \
  --stack-name mlb-predictions \
  --query "Stacks[0].Outputs[?OutputKey=='PredictionsUrl'].OutputValue" \
  --output text
```

## 5. Verify it works

```bash
# Health check (200 OK, no auth)
curl https://<your-api>.execute-api.us-east-1.amazonaws.com/prod/health

# Manually trigger the scheduler so the cache populates immediately,
# instead of waiting for the next hourly run.
aws lambda invoke \
  --function-name mlb-predictions-scheduler \
  --payload '{}' \
  /tmp/out.json
cat /tmp/out.json   # -> {"ok": true, "date": "2026-05-03", "count": 15}

# Now the API returns predictions
curl https://<your-api>.execute-api.us-east-1.amazonaws.com/prod/predictions | jq
```

## 6. Subsequent deploys

```bash
cd infrastructure
sam build --use-container && sam deploy
```

## Tearing down

```bash
sam delete --stack-name mlb-predictions
```

This removes the Lambdas, API Gateway, EventBridge rules, and the S3 bucket
(after emptying it).

## Troubleshooting

**`sam build` fails with a binary wheel error.**
Use `--use-container`. SAM will spin up the right Lambda Linux image and build
inside it.

**No predictions yet — API returns 503.**
The hourly schedule hasn't fired yet. Manually invoke the scheduler once (see
Step 5 above) to seed the cache.

**Schedule didn't fire when you expected.**
EventBridge cron is UTC-only. The template uses two rules covering the union
of EDT and EST 8am–10pm windows. CloudWatch Logs (`/aws/lambda/mlb-predictions-scheduler`)
shows every invocation.

**Bullpen ERA shows null.**
The MLB Stats API exposes per-pitcher splits, not a bullpen aggregate, so we
infer reliever vs. starter from the active roster. Early in the season, when
relievers haven't pitched enough, bullpen ERA can be null and the model falls
back to league average. This is expected.
